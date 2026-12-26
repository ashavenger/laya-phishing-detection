"""export_onnx.py - export the SINGLE-PASS fixed-order DecisionModel to ONNX (fp32, raw logits).

  python export_onnx.py --encoder answerdotai/ModernBERT-large --ckpt laya_v3.pt \
      --tokenizer answerdotai/ModernBERT-large --out laya_v3.onnx --check-urls data/processed/english_val_v3.parquet

Raw slot logits [B,2] are exported on purpose: temperature / slice calibration / abstain thresholds are applied
outside (calibration.py) so they can be refit after quantization without re-exporting.
Checks: onnx.checker + torch-vs-onnxruntime parity on --n-check URLs.
NOT TESTED against ModernBERT-large here (no torch / HF access in my sandbox). Known risks, in order:
  1. attention implementation: export uses attn_implementation='eager' (flash-attn/unpadded paths do not trace);
  2. nn.TransformerEncoder head with src_key_padding_mask (nested-tensor fast path is already disabled in your class);
  3. model > 2 GB protobuf limit: ModernBERT-large fp32 is ~1.7 GB so it fits; if you change the encoder size, enable external data.
If the parity check fails, report the max |dlogit| and the first failing op from the exporter message.
"""
from __future__ import annotations

import argparse
import importlib

import numpy as np

import dump_logits as dl
import urlprep as up


def main() -> None:
    import onnx
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-module", default="lightning_full_train_v2")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--qtype", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--check-urls", help="parquet with url column for the parity check")
    ap.add_argument("--n-check", type=int, default=32)
    ap.add_argument("--prep", choices=["none", "canon", "fit"], default="fit")
    ap.add_argument("--tld-cache", default=None)
    a = ap.parse_args()
    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)

    module = importlib.import_module(a.train_module)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.encoder, use_fast=True)
    model = dl.load_torch_model(module, a.encoder, a.ckpt, attn=a.attn).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
            return self.m(input_ids, attention_mask, marker_pos, marker_mask, qtype)

    example_urls = ["https://example.com/", "https://login.example.com/a/b/c?x=1&y=2"]
    ex = dl.build_batch(tok, dl.prep_urls(example_urls, a.prep, tok, a.max_len, a.head_max_len),
                        module.build_prompt_sequence, [0, 1], a.max_len, a.head_max_len, a.qtype)
    args = tuple(torch.from_numpy(ex[k]) for k in dl.INPUT_NAMES)
    kw = dict(input_names=dl.INPUT_NAMES, output_names=["logits"], opset_version=a.opset, do_constant_folding=True,
              dynamic_axes={**{k: {0: "batch", 1: "seq"} for k in ("input_ids", "attention_mask")},
                            **{k: {0: "batch"} for k in ("marker_pos", "marker_mask", "qtype", "logits")}})
    with torch.no_grad():
        try:
            torch.onnx.export(Wrapper(model), args, a.out, dynamo=False, **kw)
        except TypeError:  # older torch without the dynamo kwarg
            torch.onnx.export(Wrapper(model), args, a.out, **kw)
    onnx.checker.check_model(a.out)
    print(f"exported {a.out}")

    if a.check_urls:
        from onnx_tools import make_session
        urls = pd.read_parquet(a.check_urls)["url"].sample(a.n_check, random_state=0).tolist()
        urls = dl.prep_urls(urls, a.prep, tok, a.max_len, a.head_max_len)
        kw2 = dict(max_len=a.max_len, head_max_len=a.head_max_len, qtype=a.qtype)
        z_t = dl.run_batches(dl.torch_infer(model), tok, urls, module.build_prompt_sequence, [0, 1], 8, **kw2)
        z_o = dl.run_batches(dl.onnx_infer(make_session(a.out)), tok, urls, module.build_prompt_sequence, [0, 1], 8, **kw2)
        d = np.abs(z_t - z_o).max()
        print(f"torch vs onnxruntime max |dlogit| over {len(urls)} URLs: {d:.5f}  ->  {'OK' if d < 1e-2 else 'CHECK: too large'}")


if __name__ == "__main__":
    main()
