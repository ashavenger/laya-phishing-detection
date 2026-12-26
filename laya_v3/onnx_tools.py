"""onnx_tools.py - dynamic INT8 quantization, latency benchmark and fp32-vs-int8 parity for Laya ONNX files.

  python onnx_tools.py quantize --in laya_v3.onnx --out laya_v3.int8.onnx
  python onnx_tools.py bench --onnx laya_v3.onnx laya_v3.int8.onnx --tokenizer answerdotai/ModernBERT-large \
        --urls data/processed/english_val_v3.parquet --n 200 --threads 4 --prep fit

bench reports per-URL latency at batch size 1 (model only, and tokenization+prep separately), the file
size, and - for the 2nd+ model - parity against the first: max |dlogit|, mean |dP(phish)| and decision flips.
After quantizing, ALWAYS re-dump logits with the int8 file and refit calibration (fit_calibration.py).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np


def make_session(path: str, threads: int = 0):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def quantize(path_in: str, path_out: str, per_channel: bool = False, reduce_range: bool = False,
             preprocess: bool = True) -> str:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src, tmp = path_in, None
    if preprocess:
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            tmp = path_in + ".pre.onnx"
            quant_pre_process(path_in, tmp, skip_symbolic_shape=True)
            src = tmp
        except Exception as e:  # pre-processing is optional
            print(f"quant_pre_process skipped: {e}")
            tmp = None
    quantize_dynamic(src, path_out, weight_type=QuantType.QInt8, per_channel=per_channel, reduce_range=reduce_range)
    if tmp and os.path.exists(tmp):
        os.remove(tmp)
    return path_out


def size_mb(path: str) -> float:
    total = os.path.getsize(path)
    ext = path + ".data"
    return (total + (os.path.getsize(ext) if os.path.exists(ext) else 0)) / 1e6


def bench(sess, feeds_list: Sequence[Dict[str, np.ndarray]], warmup: int = 5) -> Dict[str, float]:
    names = [i.name for i in sess.get_inputs()]
    feeds_list = [{k: f[k] for k in names} for f in feeds_list]
    for i in range(warmup):
        sess.run(None, feeds_list[i % len(feeds_list)])
    ts = []
    for f in feeds_list:
        t0 = time.perf_counter()
        sess.run(None, f)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.asarray(ts)
    return {"n": len(ts), "p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)),
            "mean_ms": float(ts.mean()), "max_ms": float(ts.max())}


def run_all(sess, feeds_list: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
    names = [i.name for i in sess.get_inputs()]
    return np.concatenate([sess.run(["logits"], {k: f[k] for k in names})[0] for f in feeds_list], axis=0)


def parity(ref: np.ndarray, new: np.ndarray) -> Dict[str, float]:
    """ref/new: [N,2] slot logits (order A). Decision = phishing margin > 0."""
    mr, mn = ref[:, 1] - ref[:, 0], new[:, 1] - new[:, 0]
    pr, pn = 1 / (1 + np.exp(-mr)), 1 / (1 + np.exp(-mn))
    return {"max_abs_dlogit": float(np.abs(ref - new).max()), "mean_abs_dP": float(np.abs(pr - pn).mean()),
            "max_abs_dP": float(np.abs(pr - pn).max()), "decision_flip_rate": float(((mr > 0) != (mn > 0)).mean())}


def _bench_cli(a) -> None:
    import importlib

    import pandas as pd
    from transformers import AutoTokenizer

    import dump_logits as dl
    import urlprep as up

    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)
    module = importlib.import_module(a.train_module)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
    urls = pd.read_parquet(a.urls)["url"].sample(a.n, random_state=0).tolist()
    t0 = time.perf_counter()
    prepped = dl.prep_urls(urls, a.prep, tok, a.max_len, a.head_max_len)
    feeds = [dl.build_batch(tok, [u], module.build_prompt_sequence, [0, 1], a.max_len, a.head_max_len, a.qtype) for u in prepped]
    prep_ms = (time.perf_counter() - t0) * 1e3 / len(urls)
    print(f"prep + tokenization: {prep_ms:.2f} ms/URL   mean seq len {np.mean([f['input_ids'].shape[1] for f in feeds]):.0f}")
    ref_logits = None
    for i, path in enumerate(a.onnx):
        sess = make_session(path, a.threads)
        b = bench(sess, feeds)
        line = f"{os.path.basename(path):32s} {size_mb(path):8.1f} MB  p50 {b['p50_ms']:8.1f} ms  p95 {b['p95_ms']:8.1f} ms  mean {b['mean_ms']:8.1f} ms"
        lg = run_all(sess, feeds)
        if ref_logits is None:
            ref_logits = lg
        else:
            p = parity(ref_logits, lg)
            line += f"   vs[0]: max|dlogit| {p['max_abs_dlogit']:.4f}  mean|dP| {p['mean_abs_dP']:.5f}  flips {p['decision_flip_rate']:.4f}"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("--in", dest="inp", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--per-channel", action="store_true")
    q.add_argument("--reduce-range", action="store_true", help="try this if your CPU lacks VNNI and results drift")
    q.add_argument("--no-preprocess", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--onnx", nargs="+", required=True, help="first file is the parity reference (fp32)")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--urls", required=True)
    b.add_argument("--train-module", default="lightning_full_train_v2")
    b.add_argument("--prep", choices=["none", "canon", "fit"], default="fit")
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--threads", type=int, default=0)
    b.add_argument("--qtype", type=int, default=0)
    b.add_argument("--max-len", type=int, default=512)
    b.add_argument("--head-max-len", type=int, default=192)
    b.add_argument("--tld-cache", default=None)
    a = ap.parse_args()
    if a.cmd == "quantize":
        quantize(a.inp, a.out, a.per_channel, a.reduce_range, not a.no_preprocess)
        print(f"{a.inp}: {size_mb(a.inp):.1f} MB -> {a.out}: {size_mb(a.out):.1f} MB")
    else:
        _bench_cli(a)


if __name__ == "__main__":
    main()
