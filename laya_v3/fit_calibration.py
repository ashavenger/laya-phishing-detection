"""fit_calibration.py - fit post-hoc calibration + abstention from dumped logits.

  python dump_logits.py ... --urls english_val_v3.parquet  --out val_logits.npz
  python dump_logits.py ... --urls english_test_v3.parquet --out test_logits.npz
  python fit_calibration.py --val val_logits.npz --test test_logits.npz \
        --train-urls data/processed/english_train_v3.parquet --out calibration.json \
        --max-fpr 0.01 --max-fnr 0.05 --alpha 0.05

Fit on val (domain-grouped CV picks global / slice / feature), report on test (never fitted on).
Rerun after ANY change to the model, the prep (canonicalization/truncation) or quantization:
a calibrator is tied to the exact logits it was fit on.
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Optional

import numpy as np
import pandas as pd

import calibration as cal
import urlprep as up


def load_npz(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _domains(urls) -> list:
    return [up.host_parts(up.canonicalize(u).host)[1] for u in urls]


def per_slice_ece(p_raw: np.ndarray, p_cal: np.ndarray, y: np.ndarray, feats: Dict[str, np.ndarray],
                  min_n: int = 200, min_per_class: int = 20) -> pd.DataFrame:
    rows = []
    for dim in cal.SLICE_DIMS:
        for v in np.unique(feats[dim]):
            m = feats[dim] == v
            yy = y[m]
            if m.sum() < min_n or min((yy == 0).sum(), (yy == 1).sum()) < min_per_class:
                continue
            rows.append({"slice": f"{dim}={int(v)}", "n": int(m.sum()), "phish_rate": float(yy.mean()),
                         "ece_raw": cal.ece(p_raw[m], yy), "ece_cal": cal.ece(p_cal[m], yy)})
    return pd.DataFrame(rows)


def run(val: Dict[str, np.ndarray], test: Optional[Dict[str, np.ndarray]], train_urls, max_fpr: float,
        max_fnr: float, alpha: float, out: Optional[str], kinds=cal.DEFAULT_KINDS) -> Dict:
    tld = cal.build_tld_freq(train_urls)
    zv, yv = cal.margin_from_slots(val["logits"].astype(float)), val["label"].astype(int)
    fv = cal.cal_features(val["url"], tld)
    best, cv = cal.select_by_grouped_cv(zv, yv, fv, _domains(val["url"]), tld, kinds=kinds)
    print("\n== domain-grouped CV on val (lower is better)")
    print(pd.DataFrame(cv).T[["brier", "nll", "ece_top", "ece_pos"]].round(4).to_string())
    print(f"chosen: {best}")

    calib = cal.fit_calibrator(best, zv, yv, fv, tld)
    pv = calib.proba(zv, fv)
    calib.band = cal.fit_abstain(pv, yv, max_fpr, max_fnr)
    calib.conformal = cal.fit_conformal(pv, yv, alpha)
    print(f"global T = {calib.T_global:.4f}   band lo/hi = {calib.band['lo']:.4f}/{calib.band['hi']:.4f} "
          f"(attainable={calib.band['targets_attainable']})   conformal q0/q1 = {calib.conformal['q0']:.4f}/{calib.conformal['q1']:.4f}")
    report: Dict = {"chosen": best, "cv": cv, "T_global": calib.T_global}

    if test is not None:
        zt, yt = cal.margin_from_slots(test["logits"].astype(float)), test["label"].astype(int)
        ft = cal.cal_features(test["url"], tld)
        p_raw = 1 / (1 + np.exp(-zt))
        rows = {"raw (T=1)": cal.metrics(p_raw, yt)}
        for kind in kinds:
            c = cal.fit_calibrator(kind, zv, yv, fv, tld)
            rows[kind] = cal.metrics(c.proba(zt, ft), yt)
        tab = pd.DataFrame(rows).T[["n", "brier", "nll", "ece_top", "ece_pos", "auroc", "fpr@95tpr", "tpr@1%fpr"]]
        tab.insert(2, "PHI_brier", tab.loc["raw (T=1)", "brier"] - tab["brier"])  # post-hoc improvement (CalArena)
        print("\n== TEST (calibrators fit on val only)")
        print(tab.round(4).to_string())
        pt = calib.proba(zt, ft)
        print("\n== per-slice top-label ECE on test (raw vs chosen)")
        ps = per_slice_ece(p_raw, pt, yt, ft)
        print(ps.round(4).to_string(index=False))
        d_band = cal.decision_report(cal.abstain_decisions(pt, calib.band), yt)
        d_cf = cal.decision_report(cal.conformal_sets(pt, calib.conformal), yt)
        in1 = ((1 - pt) <= calib.conformal["q1"])[yt == 1].mean()
        in0 = (pt <= calib.conformal["q0"])[yt == 0].mean()
        print(f"\n== abstain band on test (targets FPR<={max_fpr}, FNR<={max_fnr}): {json.dumps({k: round(v, 4) for k, v in d_band.items()})}")
        print(f"== conformal on test (alpha={alpha}): {json.dumps({k: round(v, 4) for k, v in d_cf.items()})}")
        print(f"   class-conditional coverage: phishing {in1:.3f}, legit {in0:.3f} (target >= {1 - alpha:.2f})")
        report.update({"test": rows, "band_test": d_band, "conformal_test": d_cf,
                       "conformal_coverage": {"phishing": float(in1), "legit": float(in0)},
                       "per_slice": ps.to_dict("records")})
    if out:
        calib.to_json(out)
        print(f"\nwrote {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test")
    ap.add_argument("--train-urls", required=True, help="parquet with a url column (for TLD frequency buckets)")
    ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--max-fnr", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tld-cache", default=None)
    ap.add_argument("--report-json")
    a = ap.parse_args()
    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)
    train_urls = pd.read_parquet(a.train_urls, columns=["url"])["url"].tolist()
    rep = run(load_npz(a.val), load_npz(a.test) if a.test else None, train_urls, a.max_fpr, a.max_fnr, a.alpha, a.out)
    if a.report_json:
        with open(a.report_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, default=float)


if __name__ == "__main__":
    main()
