"""augment_dataset.py - build the retrain set without the root-vs-deep-path shortcut.

  python augment_dataset.py --train data/processed/english_train.parquet \
      --crawled out/benign_deep.parquet --split train --out data/processed/english_train_v3.parquet
  python augment_dataset.py --train data/processed/english_val.parquet \
      --crawled out/benign_deep.parquet --split val --no-synthetic --out data/processed/english_val_v3.parquet

Pipeline
  1. Real deep benign URLs (from collect_benign_paths.py, filtered to this split's domains) are added.
  2. Benign bare roots are down-sampled so the benign path share does not exceed the phishing path share.
  3. Marginal matching (train only, skip with --no-synthetic): for every structural feature
     (path, query, subdomain, www, http, port) find the class with the LOWER rate and apply the op
     to a fraction of its eligible rows so the two class rates meet. The op *content*
     (template vocabulary, ports, subdomains, query params) is identical for both classes, only the
     application probability differs, so template tokens cannot carry the label.
  Evaluation splits should get real crawled URLs only (--no-synthetic): never measure FPR on synthetic paths.
"""
from __future__ import annotations

import argparse
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import urlprep as up

# op name -> (feature it raises, applies to rows where feature is 0)
# order matters: 'www' also raises has_subdomain, so it runs before the generic subdomain op
MATCH_FEATURES = [("path", "has_path"), ("query", "has_query"), ("www", "has_www"),
                  ("subdomain", "has_subdomain"), ("http", "is_http"), ("port", "has_port")]


def compose(train: pd.DataFrame, crawled: Optional[pd.DataFrame], seed: int,
            max_deep_per_domain: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = train.copy()
    if "source" not in df:
        df["source"] = "orig"
    df["is_synthetic"] = False
    df["aug_ops"] = ""
    if crawled is not None and len(crawled):
        c = crawled[crawled["domain"].isin(set(df["domain"]))].copy()
        c = c.sample(frac=1, random_state=seed).groupby("domain", sort=False).head(max_deep_per_domain)
        c["label"] = 0
        c["is_synthetic"] = False
        c["aug_ops"] = ""
        df = pd.concat([df, c[df.columns.intersection(c.columns)]], ignore_index=True)
        # step 2: cap benign bare-root share so benign path share can reach the phishing path share
        has_path = np.array([up.canonicalize(u).has_path for u in df["url"]])
        y = df["label"].to_numpy()
        phish_share = float(has_path[y == 1].mean()) if (y == 1).any() else 0.7
        ben_deep = int((has_path & (y == 0)).sum())
        ben_root_idx = np.flatnonzero(~has_path & (y == 0))
        if phish_share > 0 and ben_deep > 0:
            roots_wanted = int(ben_deep * (1 - phish_share) / phish_share)
            if roots_wanted < len(ben_root_idx):
                drop = rng.choice(ben_root_idx, len(ben_root_idx) - roots_wanted, replace=False)
                df = df.drop(index=df.index[drop]).reset_index(drop=True)
    return df


def match_marginals(df: pd.DataFrame, seed: int, features=MATCH_FEATURES, max_rate: float = 0.95,
                    verbose: bool = True) -> pd.DataFrame:
    rng = random.Random(seed)
    df = df.copy().reset_index(drop=True)
    all_f = [up.url_features(u) for u in df["url"]]
    feats = {f: np.array([x[f] for x in all_f], dtype=bool) for _, f in features}
    y = df["label"].to_numpy()
    y0, y1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    for op_name, feat in features:
        col = feats[feat]
        r0, r1 = float(col[y0].mean()), float(col[y1].mean())
        lo_idx, lo_rate, hi_rate = (y0, r0, r1) if r0 < r1 else (y1, r1, r0)
        if hi_rate - lo_rate < 0.01 or lo_rate >= 1:
            if verbose:
                print(f"[match] {feat:14s} benign={r0:.3f} phish={r1:.3f} -> skip")
            continue
        p = (min(hi_rate, max_rate) - lo_rate) / (1 - lo_rate)
        op, changed = up.OPS[op_name], 0
        for i in lo_idx:
            if col[i] or rng.random() >= p:
                continue
            c = up.canonicalize(df.at[i, "url"])
            if op_name == "http" and c.scheme != "https":
                continue
            new = op(c, rng)
            if new is None:
                continue
            nu = new.render()
            df.at[i, "url"] = nu
            df.at[i, "is_synthetic"] = True
            df.at[i, "aug_ops"] = (df.at[i, "aug_ops"] + "," + op_name).strip(",")
            nf = up.url_features(nu)
            for _, f in features:
                feats[f][i] = bool(nf[f])
            changed += 1
        if verbose:
            cls = "benign" if lo_idx is y0 else "phish"
            print(f"[match] {feat:14s} benign={r0:.3f} phish={r1:.3f} -> raised {cls} via '{op_name}' on {changed} rows (p={p:.3f})")
    return df


def build_additive(train: pd.DataFrame, crawled: Optional[pd.DataFrame], seed: int = 13,
                   max_deep_per_domain: int = 6, verbose: bool = True) -> pd.DataFrame:
    rng = random.Random(seed)
    df = train.copy()
    if "source" not in df:
        df["source"] = "orig"
    df["is_synthetic"] = False
    df["aug_ops"] = ""

    # 1. Real crawled paths
    if crawled is not None and len(crawled):
        c = crawled[crawled["domain"].isin(set(df["domain"]))].copy()
        c = c.sample(frac=1, random_state=seed).groupby("domain", sort=False).head(max_deep_per_domain)
        c["label"] = 0
        c["is_synthetic"] = False
        c["aug_ops"] = ""
        df = pd.concat([df, c[df.columns.intersection(c.columns)]], ignore_index=True)

    # 2. Additive generation
    new_rows: List[Dict] = []
    for _, row in train.iterrows():
        u = row["url"]
        lbl = int(row["label"])
        d = row.get("domain", "")
        c = up.canonicalize(u)
        if lbl == 0:
            if not c.has_path:
                new_c = up.op_add_template_path(c, rng)
                if new_c:
                    new_rows.append({
                        "url": new_c.render(),
                        "label": 0,
                        "source": "aug_path",
                        "domain": d,
                        "is_synthetic": True,
                        "aug_ops": "path",
                    })
        elif lbl == 1:
            if c.has_path:
                new_c = up.replace(c, path="/", query="")
                new_rows.append({
                    "url": new_c.render(),
                    "label": 1,
                    "source": "aug_root",
                    "domain": d,
                    "is_synthetic": True,
                    "aug_ops": "root",
                })
            else:
                new_c = up.op_add_template_path(c, rng)
                if new_c:
                    new_rows.append({
                        "url": new_c.render(),
                        "label": 1,
                        "source": "aug_path",
                        "domain": d,
                        "is_synthetic": True,
                        "aug_ops": "path",
                    })

    if new_rows:
        aug_add = pd.DataFrame(new_rows)
        df = pd.concat([df, aug_add[df.columns.intersection(aug_add.columns)]], ignore_index=True)

    df = df.drop_duplicates(subset=["url", "label"]).reset_index(drop=True)
    df = match_marginals(df, seed=seed, verbose=verbose)
    df = df.drop_duplicates(subset=["url", "label"]).reset_index(drop=True)
    return df


def build(train: pd.DataFrame, crawled: Optional[pd.DataFrame], seed: int = 13, synthetic: bool = True,
          max_deep_per_domain: int = 6, verbose: bool = True, additive: bool = False) -> pd.DataFrame:
    if additive:
        return build_additive(train, crawled, seed=seed, max_deep_per_domain=max_deep_per_domain, verbose=verbose)
    df = compose(train, crawled, seed, max_deep_per_domain)
    if synthetic:
        df = match_marginals(df, seed, verbose=verbose)
    df = df.drop_duplicates(subset=["url", "label"]).reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="existing split parquet (url,label,source,domain)")
    ap.add_argument("--crawled", help="output of collect_benign_paths.py")
    ap.add_argument("--split", default=None, help="train|val|test: keep only crawled rows of this split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--additive", action="store_true", help="expand dataset additively rather than in-place")
    ap.add_argument("--max-deep-per-domain", type=int, default=6)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tld-cache", default=None)
    a = ap.parse_args()
    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)
    train = pd.read_parquet(a.train)
    crawled = pd.read_parquet(a.crawled) if a.crawled else None
    if crawled is not None and a.split and "split" in crawled:
        crawled = crawled[crawled["split"] == a.split]
    out = build(train, crawled, a.seed, synthetic=not a.no_synthetic, max_deep_per_domain=a.max_deep_per_domain, additive=a.additive)
    out.to_parquet(a.out, index=False)
    print(f"wrote {len(out)} rows -> {a.out}  (synthetic rows: {int(out['is_synthetic'].sum())})")
    import audit_shortcuts as au
    rep = au.run(out, None, None, do_probes=False, sample=100_000)
    print(rep["rates"].loc[["has_path", "has_query", "has_subdomain", "has_www", "is_http", "has_port"]].round(3).to_string())
    print("\nsingle-feature AUC (target ~0.5):")
    print(rep["single_feature_auc"].head(8).round(3).to_string())


if __name__ == "__main__":
    main()
