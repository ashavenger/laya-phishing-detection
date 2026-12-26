"""audit_shortcuts.py - find class-leaking surface features before (and after) retraining.

  python audit_shortcuts.py --train data/processed/english_train.parquet \
         --val data/processed/english_val.parquet \
         --tokenizer answerdotai/ModernBERT-large --json audit_before.json

What it reports
  1. per-class rates of structural features (has_path, has_query, has_subdomain, http, port, ...)
  2. single-feature AUC vs label (0.5 = no leak). The V2 shortcut shows up as has_path AUC ~0.86.
  3. path/query tokens with the most extreme class log-odds (template-word leaks)
  4. probes: host-only and path+query-only char n-gram logistic regression, trained on
     train and scored on the domain-disjoint val set
  5. (with --tokenizer) per-class truncation rate: old right-chop vs structure-aware
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import urlprep as up

BINARY = ["has_path", "has_query", "has_subdomain", "has_www", "is_http", "has_port",
          "has_userinfo", "is_ip", "is_idn", "ext_php", "is_platform_host"]
NUMERIC = ["path_depth", "url_len", "host_len", "query_len", "n_host_labels"]


def featurize(df: pd.DataFrame, url_col: str = "url") -> pd.DataFrame:
    return pd.DataFrame([up.url_features(u) for u in df[url_col]], index=df.index)


def class_rates(F: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cols = BINARY + NUMERIC
    out = F[cols].groupby(y.values).mean().T
    out.columns = [f"class{c}" for c in out.columns]
    out["gap"] = out.get("class1", 0) - out.get("class0", 0)
    return out


def single_feature_auc(F: pd.DataFrame, y: pd.Series) -> pd.Series:
    res = {}
    for c in BINARY + NUMERIC:
        v = F[c].to_numpy()
        res[c] = float("nan") if np.ptp(v) == 0 else roc_auc_score(y, v)
    s = pd.Series(res)
    return s.reindex((s - 0.5).abs().sort_values(ascending=False).index)


_TOK = re.compile(r"[a-z0-9]+")


def _pathq(url: str) -> str:
    c = up.canonicalize(url)
    return c.path + ("?" + c.query if c.query else "")


def path_token_leak(df: pd.DataFrame, y: pd.Series, min_support: int = 50, top: int = 15) -> Dict[str, pd.DataFrame]:
    docs = [set(t for t in _TOK.findall(_pathq(u).lower()) if len(t) >= 3 and not t.isdigit()) for u in df["url"]]
    c = [Counter(), Counter()]
    for d, lab in zip(docs, y.to_numpy()):
        c[int(lab)].update(d)
    n = [int((y == 0).sum()), int((y == 1).sum())]
    rows = []
    for tok in set(c[0]) | set(c[1]):
        a, b = c[0][tok], c[1][tok]
        if a + b < min_support:
            continue
        lo = math.log((b + 0.5) / (n[1] + 1)) - math.log((a + 0.5) / (n[0] + 1))
        rows.append((tok, a, b, lo))
    t = pd.DataFrame(rows, columns=["token", "n_benign", "n_phish", "logodds_phish_vs_benign"])
    t = t.sort_values("logodds_phish_vs_benign")
    return {"benign_leaning": t.head(top), "phish_leaning": t.tail(top).iloc[::-1]}


def _probe(train_txt, ytr, val_txt, yva, max_rows: int, seed: int) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    if len(train_txt) > max_rows:
        idx = rng.choice(len(train_txt), max_rows, replace=False)
        train_txt, ytr = [train_txt[i] for i in idx], ytr[idx]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, max_features=200_000, sublinear_tf=True)
    Xtr = vec.fit_transform(train_txt)
    clf = LogisticRegression(max_iter=300, solver="liblinear", class_weight="balanced").fit(Xtr, ytr)
    return float(roc_auc_score(yva, clf.predict_proba(vec.transform(val_txt))[:, 1]))


def probes(train: pd.DataFrame, val: pd.DataFrame, max_rows: int = 120_000, seed: int = 0) -> Dict[str, float]:
    ytr, yva = train["label"].to_numpy(), val["label"].to_numpy()
    ct = [up.canonicalize(u) for u in train["url"]]
    cv = [up.canonicalize(u) for u in val["url"]]
    host_tr, host_va = [c.host for c in ct], [c.host for c in cv]
    pq_tr = [c.path + ("?" + c.query if c.query else "") for c in ct]
    pq_va = [c.path + ("?" + c.query if c.query else "") for c in cv]
    return {
        "host_only_auc": _probe(host_tr, ytr, host_va, yva, max_rows, seed),
        "path_query_only_auc": _probe(pq_tr, ytr, pq_va, yva, max_rows, seed),
    }


def truncation_report(df: pd.DataFrame, tok, max_len: int = 512, head_max_len: int = 192) -> pd.DataFrame:
    room = up.compute_room(tok, max_len, head_max_len)
    rows = []
    for lab, g in df.groupby("label"):
        old = [len(tok(u.replace(getattr(tok, "mask_token", "[MASK]"), " "), add_special_tokens=False)["input_ids"]) > room
               for u in g["url"]]
        fits = [up.fit_url_to_budget(u, tok, room) for u in g["url"]]
        rows.append({"label": lab, "n": len(g), "room": room,
                     "old_right_chop_rate": float(np.mean(old)),
                     "needs_cut_after_canon_rate": float(np.mean([f.truncated for f in fits])),
                     "host_cut_rate": float(np.mean([f.host_truncated for f in fits])),
                     "p99_url_tokens": float(np.percentile([f.n_tokens for f in fits], 99))})
    return pd.DataFrame(rows)


def run(train: pd.DataFrame, val: Optional[pd.DataFrame] = None, tok=None, sample: int = 0, seed: int = 0,
        do_probes: bool = True) -> Dict:
    if sample and len(train) > sample:
        train = train.sample(sample, random_state=seed)
    F = featurize(train)
    y = train["label"]
    rep: Dict = {"n": int(len(train)), "label_counts": {int(k): int(v) for k, v in y.value_counts().items()}}
    rep["rates"] = class_rates(F, y)
    rep["single_feature_auc"] = single_feature_auc(F, y)
    rep["path_token_leak"] = path_token_leak(train, y)
    if do_probes and val is not None:
        rep["probes"] = probes(train, val, seed=seed)
    if tok is not None:
        rep["truncation"] = truncation_report(train, tok)
    return rep


def _print(rep: Dict) -> None:
    print(f"\n== rows: {rep['n']}  labels: {rep['label_counts']}")
    print("\n== per-class feature rates (class0=benign, class1=phishing)")
    print(rep["rates"].round(4).to_string())
    print("\n== single-feature AUC (0.5 = no leak)")
    print(rep["single_feature_auc"].round(3).to_string())
    for k, t in rep["path_token_leak"].items():
        print(f"\n== path/query tokens, {k}")
        print(t.round(2).to_string(index=False))
    if "probes" in rep:
        print("\n== probes (train->val, domain-disjoint)")
        for k, v in rep["probes"].items():
            print(f"{k}: {v:.3f}")
    if "truncation" in rep:
        print("\n== truncation")
        print(rep["truncation"].round(4).to_string(index=False))


def _jsonable(rep: Dict) -> Dict:
    out = {}
    for k, v in rep.items():
        if isinstance(v, pd.DataFrame):
            out[k] = v.reset_index().to_dict("records")
        elif isinstance(v, pd.Series):
            out[k] = v.to_dict()
        elif isinstance(v, dict):
            out[k] = {kk: (vv.to_dict("records") if isinstance(vv, pd.DataFrame) else vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--tokenizer", help="HF id/path of a FAST tokenizer (e.g. answerdotai/ModernBERT-large)")
    ap.add_argument("--sample", type=int, default=0, help="subsample train rows for speed")
    ap.add_argument("--tld-cache", default=None, help="e.g. data/.tld_cache")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.tld_cache:
        up._EXTRACTOR = None
        up.get_extractor(cache_dir=a.tld_cache)
    train = pd.read_parquet(a.train)
    val = pd.read_parquet(a.val) if a.val else None
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
    rep = run(train, val, tok, a.sample, do_probes=not a.no_probes)
    _print(rep)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(_jsonable(rep), f, indent=2, default=float)


if __name__ == "__main__":
    main()
