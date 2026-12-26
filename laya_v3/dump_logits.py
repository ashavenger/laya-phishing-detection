"""dump_logits.py - run a Laya model (torch checkpoint OR ONNX file) over a parquet and save slot logits.

  # V2 or V3 torch checkpoint
  python dump_logits.py --backend torch --encoder answerdotai/ModernBERT-large --ckpt laya_v3.pt \
      --urls data/processed/english_val_v3.parquet --prep fit --both-orders --out val_logits.npz
  # exported / quantized ONNX
  python dump_logits.py --backend onnx --onnx laya_v3.int8.onnx --tokenizer answerdotai/ModernBERT-large \
      --urls data/processed/english_val_v3.parquet --prep fit --out val_logits_int8.npz

Output npz: url, label, logits [N,2] (order A: [legitimate, phishing]) and, with --both-orders,
logits_b [N,2] (order B: [phishing, legitimate]).

--prep   none  pass raw URLs to your build_prompt_sequence (V2 behaviour)
         canon canonicalize first
         fit   canonicalize + structure-aware fit to the token room (V3); use this with an UNPATCHED builder
               or a patched one (a URL that already fits is passed through unchanged).
ADAPT: load_torch_model() assumes the checkpoint is a state_dict (optionally wrapped) for DecisionModel;
       --qtype is the question-type id your training used for 'choice question' (default 0).
"""
from __future__ import annotations

import argparse
import importlib
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

import urlprep as up

INPUT_NAMES = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]


def prep_urls(urls: Sequence[str], mode: str, tok, max_len: int, head_max_len: int) -> List[str]:
    if mode == "none":
        return list(urls)
    if mode == "canon":
        return [up.canonical_str(u) for u in urls]
    room = up.compute_room(tok, max_len, head_max_len)
    return [up.fit_url_to_budget(u, tok, room).text for u in urls]


def build_batch(tok, urls: Sequence[str], builder: Callable, order: List[int], max_len: int = 512,
                head_max_len: int = 192, qtype: int = 0, pad_id: Optional[int] = None) -> Dict[str, np.ndarray]:
    pad = pad_id if pad_id is not None else (getattr(tok, "pad_token_id", None) or 0)
    seqs = [builder(tok, u, order, max_len=max_len, head_max_len=head_max_len) for u in urls]
    B, L = len(seqs), max(len(s[0]) for s in seqs)
    ids = np.full((B, L), pad, dtype=np.int64)
    am = np.zeros((B, L), dtype=np.int64)
    mp = np.zeros((B, 2), dtype=np.int64)
    for i, (s, mk) in enumerate(seqs):
        ids[i, : len(s)] = s
        am[i, : len(s)] = 1
        mp[i, :] = mk[:2]
    return {"input_ids": ids, "attention_mask": am, "marker_pos": mp,
            "marker_mask": np.ones((B, 2), dtype=bool), "qtype": np.full((B,), qtype, dtype=np.int64)}


def run_batches(infer: Callable[[Dict[str, np.ndarray]], np.ndarray], tok, urls: Sequence[str], builder: Callable,
                order: List[int], bs: int = 32, **kw) -> np.ndarray:
    """Length-sorted batching; returns logits [N,2] in the original order."""
    lens = [len(u) for u in urls]
    idx = np.argsort(lens)
    out = np.zeros((len(urls), 2), dtype=np.float32)
    for s in range(0, len(urls), bs):
        sel = idx[s: s + bs]
        out[sel] = infer(build_batch(tok, [urls[i] for i in sel], builder, order, **kw))
    return out


def load_torch_model(module, encoder_id: str, ckpt: str, head_layers: int = 2, attn: str = "eager"):
    import torch
    from transformers import AutoModel

    try:
        enc = AutoModel.from_pretrained(encoder_id, attn_implementation=attn)
    except Exception:
        enc = AutoModel.from_pretrained(encoder_id)
    model = module.DecisionModel(enc, head_layers=head_layers)
    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"WARNING load_state_dict: missing={list(missing)[:5]}... unexpected={list(unexpected)[:5]}...")
    return model.eval()


def torch_infer(model, device: str = "cpu"):
    import torch

    model.to(device)

    @torch.no_grad()
    def f(feeds: Dict[str, np.ndarray]) -> np.ndarray:
        t = {k: torch.from_numpy(v).to(device) for k, v in feeds.items()}
        t["marker_mask"] = t["marker_mask"].bool()
        return model(t["input_ids"], t["attention_mask"], t["marker_pos"], t["marker_mask"], t["qtype"]).float().cpu().numpy()

    return f


def onnx_infer(sess):
    names = [i.name for i in sess.get_inputs()]

    def f(feeds: Dict[str, np.ndarray]) -> np.ndarray:
        return sess.run(["logits"], {k: feeds[k] for k in names})[0]

    return f


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "onnx"], required=True)
    ap.add_argument("--urls", required=True, help="parquet with url,label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-module", default="lightning_full_train_v2")
    ap.add_argument("--encoder", help="HF id/path of the ModernBERT encoder (torch backend)")
    ap.add_argument("--ckpt", help="DecisionModel state_dict (torch backend)")
    ap.add_argument("--onnx", help="onnx file (onnx backend)")
    ap.add_argument("--tokenizer", help="HF tokenizer id/path (default: --encoder)")
    ap.add_argument("--prep", choices=["none", "canon", "fit"], default="fit")
    ap.add_argument("--qtype", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-max-len", type=int, default=192)
    ap.add_argument("--both-orders", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tld-cache", default=None)
    a = ap.parse_args()
    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)
    from transformers import AutoTokenizer

    module = importlib.import_module(a.train_module)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.encoder, use_fast=True)
    df = pd.read_parquet(a.urls)
    if a.limit:
        df = df.sample(a.limit, random_state=0)
    urls = prep_urls(df["url"].tolist(), a.prep, tok, a.max_len, a.head_max_len)
    if a.backend == "torch":
        infer = torch_infer(load_torch_model(module, a.encoder, a.ckpt), a.device)
    else:
        from onnx_tools import make_session
        infer = onnx_infer(make_session(a.onnx, a.threads))
    kw = dict(max_len=a.max_len, head_max_len=a.head_max_len, qtype=a.qtype)
    out = {"url": np.array(df["url"].tolist()), "label": df["label"].to_numpy().astype(int),
           "logits": run_batches(infer, tok, urls, module.build_prompt_sequence, [0, 1], a.bs, **kw)}
    if a.both_orders:
        out["logits_b"] = run_batches(infer, tok, urls, module.build_prompt_sequence, [1, 0], a.bs, **kw)
        pa = 1 / (1 + np.exp(-(out["logits"][:, 1] - out["logits"][:, 0])))
        pb = 1 / (1 + np.exp(-(out["logits_b"][:, 0] - out["logits_b"][:, 1])))
        print(f"position gap mean|P_A - P_B| = {np.abs(pa - pb).mean():.5f}")
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
