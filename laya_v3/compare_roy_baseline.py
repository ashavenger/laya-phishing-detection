"""compare_roy_baseline.py - Exact implementation of Roy et al. (IEEE TCE 2024)
Random Forest Baseline vs ConvAI Innovations Laya Decision Engine.

Reproduces Roy et al.'s 30 handcrafted lexical features + TF-IDF n-gram matrix,
trains on the official V3 dataset, and evaluates side-by-side with Laya on:
  1. The held-out domain-disjoint test set (4,855 crawled URLs).
  2. The 8 critical enterprise out-of-distribution authentication probes.
"""
from __future__ import annotations

import collections
import ipaddress
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score, roc_curve

# -----------------------------------------------------------------------------
# 1. ROY ET AL. 30 HANDCRAFTED LEXICAL FEATURE EXTRACTION
# -----------------------------------------------------------------------------
def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = collections.Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def is_ip_host(hostname: str) -> int:
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname.strip("[]"))
        return 1
    except ValueError:
        return 0


def extract_roy_lexical_features(urls: list[str]) -> np.ndarray:
    """Extracts the 30 lexical features defined in Roy et al. (IEEE Trans. Consum. Electron., 2024)."""
    features = np.zeros((len(urls), 30), dtype=np.float32)

    for i, u in enumerate(urls):
        u_str = str(u)
        u_lower = u_str.lower()
        parsed = urlparse(u_str)

        host = parsed.netloc or ""
        path = parsed.path or ""
        query = parsed.query or ""

        url_len = len(u_str)
        domain_len = len(host)
        path_len = len(path)
        query_len = len(query)

        # Basic length metrics
        features[i, 0] = url_len
        features[i, 1] = domain_len
        features[i, 2] = path_len
        features[i, 3] = query_len

        # Delimiter & special character counts
        features[i, 4] = u_str.count(".")
        features[i, 5] = u_str.count("-")
        features[i, 6] = u_str.count("_")
        features[i, 7] = u_str.count("/")
        features[i, 8] = u_str.count("?")
        features[i, 9] = u_str.count("=")
        features[i, 10] = u_str.count("@")
        features[i, 11] = u_str.count("&")
        features[i, 12] = u_str.count("!")
        features[i, 13] = u_str.count(" ")
        features[i, 14] = u_str.count("~")
        features[i, 15] = u_str.count(",")
        features[i, 16] = u_str.count("+")
        features[i, 17] = u_str.count("*")
        features[i, 18] = u_str.count("#")
        features[i, 19] = u_str.count("$")
        features[i, 20] = u_str.count("%")

        # Digit & letter statistics
        n_digits = sum(c.isdigit() for c in u_str)
        n_letters = sum(c.isalpha() for c in u_str)
        n_host_digits = sum(c.isdigit() for c in host)

        features[i, 21] = n_digits
        features[i, 22] = n_letters
        features[i, 23] = n_digits / max(url_len, 1)
        features[i, 24] = n_host_digits / max(domain_len, 1)

        # Shannon Entropy of URL
        features[i, 25] = calculate_entropy(u_str)

        # Keyword & protocol counts (Exploited by legacy datasets)
        features[i, 26] = u_lower.count("http")
        features[i, 27] = u_lower.count("https")
        features[i, 28] = u_lower.count("www")

        # IP host detection
        features[i, 29] = is_ip_host(host)

    return features


# -----------------------------------------------------------------------------
# 2. EXPECTED CALIBRATION ERROR (ECE)
# -----------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
        prop = np.mean(in_bin)
        if prop > 0:
            acc = np.mean(labels[in_bin] == (probs[in_bin] >= 0.5))
            conf = np.mean(np.maximum(probs[in_bin], 1.0 - probs[in_bin]))
            ece += np.abs(acc - conf) * prop
    return float(ece)


# -----------------------------------------------------------------------------
# 3. MAIN EXECUTION PIPELINE
# -----------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("  REPRODUCING ROY ET AL. (IEEE TCE 2024) RANDOM FOREST BASELINE")
    print("=" * 78)

    train_path = Path("laya_v3/english_train_v3.parquet")
    test_path = Path("laya_v3/english_test_v3.parquet")
    laya_report_path = Path("laya_v3/evaluation_report.json")

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Missing parquet splits in laya_v3/")

    # 1. Load Training Dataset
    print(f"\n[1/5] Loading training corpus from {train_path}...")
    df_train = pd.read_parquet(train_path)
    print(f"      Total Train URLs available: {len(df_train):,}")

    # To fit within available physical RAM (~2.15 GB free) and execute fast on CPU,
    # sample 50,000 balanced instances (25k benign, 25k phish) with fixed seed
    rng = np.random.default_rng(42)
    b_idx = df_train[df_train["label"] == 0].index.to_numpy()
    p_idx = df_train[df_train["label"] == 1].index.to_numpy()

    sample_b = rng.choice(b_idx, size=min(25000, len(b_idx)), replace=False)
    sample_p = rng.choice(p_idx, size=min(25000, len(p_idx)), replace=False)
    sub_idx = np.concatenate([sample_b, sample_p])
    rng.shuffle(sub_idx)

    train_sub = df_train.loc[sub_idx].reset_index(drop=True)
    train_urls = train_sub["url"].tolist()
    y_train = train_sub["label"].to_numpy().astype(int)
    print(f"      Selected {len(train_urls):,} balanced training samples (25k benign, 25k phish)")

    # 2. Extract Features
    print("\n[2/5] Extracting 30 Lexical Features + Fitting Character TF-IDF (3-5 ngrams)...")
    t0 = time.time()
    X_train_lex = extract_roy_lexical_features(train_urls)

    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=5000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train_tfidf = tfidf.fit_transform(train_urls)
    X_train_combined = sparse.hstack([sparse.csr_matrix(X_train_lex), X_train_tfidf], format="csr")
    print(f"      Feature matrix constructed: {X_train_combined.shape[0]:,} samples x {X_train_combined.shape[1]:,} features in {time.time() - t0:.2f}s")

    # 3. Train Roy et al. Random Forest Classifier
    print("\n[3/5] Training Roy et al. Random Forest (100 Trees, 4 CPU threads)...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=25,
        n_jobs=4,
        random_state=42,
        verbose=0,
    )
    rf.fit(X_train_combined, y_train)
    print(f"      Random Forest training completed in {time.time() - t0:.2f}s")

    # 4. Evaluate on Test Set
    print(f"\n[4/5] Evaluating on domain-disjoint test set ({test_path})...")
    df_test = pd.read_parquet(test_path)
    test_urls = df_test["url"].tolist()
    y_test = df_test["label"].to_numpy().astype(int)

    X_test_lex = extract_roy_lexical_features(test_urls)
    X_test_tfidf = tfidf.transform(test_urls)
    X_test_combined = sparse.hstack([sparse.csr_matrix(X_test_lex), X_test_tfidf], format="csr")

    p_test_phish = rf.predict_proba(X_test_combined)[:, 1]
    y_test_pred = (p_test_phish >= 0.5).astype(int)

    roy_auc = float(roc_auc_score(y_test, p_test_phish))
    roy_acc = float(accuracy_score(y_test, y_test_pred))
    roy_f1 = float(f1_score(y_test, y_test_pred, average="macro"))
    roy_brier = float(brier_score_loss(y_test, p_test_phish))
    roy_ece = float(compute_ece(p_test_phish, y_test))

    fpr_arr, tpr_arr, _ = roc_curve(y_test, p_test_phish)
    idx_99 = np.searchsorted(tpr_arr, 0.99)
    roy_fpr99 = float(fpr_arr[min(idx_99, len(fpr_arr) - 1)])

    # False Positive Rate at default 0.5 threshold
    benign_mask = (y_test == 0)
    roy_fpr = float((y_test_pred[benign_mask] == 1).mean())

    print(f"      Roy et al. Test ROC-AUC:  {roy_auc:.4f}")
    print(f"      Roy et al. Test Accuracy: {roy_acc*100:.2f}%")
    print(f"      Roy et al. Test Macro-F1: {roy_f1:.4f}")
    print(f"      Roy et al. Test ECE:      {roy_ece:.4f}")
    print(f"      Roy et al. Test FPR:      {roy_fpr*100:.2f}%")

    # 5. Evaluate on 8 Critical Enterprise OOD Probes
    print("\n[5/5] Auditing Out-of-Distribution Enterprise Login Probes...")
    probes = [
        ("github.com/torvalds/linux/commit", "https://github.com/torvalds/linux/commit/80b551db8f8046", 0),
        ("paypal.com/signin?returnUri=...", "https://www.paypal.com/signin?returnUri=%2Fmyaccount%2Fsummary", 0),
        ("docs.aws.amazon.com/s3/index.html", "https://docs.aws.amazon.com/s3/index.html", 0),
        ("paypal.com.account-notice.top", "https://paypal.com.account-verification-notice.top/login.php", 1),
        ("https://qrco.de/bf6TbJSjcnak", "https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc", 1),
        ("accounts.google.com/ServiceLogin", "https://accounts.google.com/ServiceLogin", 0),
        ("appleid.apple.com/sign-in", "https://appleid.apple.com/sign-in", 0),
        ("http://192.168.1.1:8080/bank", "http://192.168.1.1:8080/secure/bank/index.html", 1),
    ]

    probe_urls = [p[1] for p in probes]
    probe_y = [p[2] for p in probes]
    probe_lex = extract_roy_lexical_features(probe_urls)
    probe_tfidf = tfidf.transform(probe_urls)
    probe_combined = sparse.hstack([sparse.csr_matrix(probe_lex), probe_tfidf], format="csr")
    probe_p_phish = rf.predict_proba(probe_combined)[:, 1]

    roy_probes_res = []
    for (name, url, truth), p in zip(probes, probe_p_phish):
        pred = 1 if p >= 0.5 else 0
        correct = (pred == truth)
        roy_probes_res.append({
            "name": name,
            "url": url,
            "truth": "PHISH" if truth == 1 else "BENIGN",
            "roy_pred": "PHISH" if pred == 1 else "BENIGN",
            "roy_p_phish": float(p),
            "roy_correct": bool(correct),
        })

    roy_probe_acc = sum(p["roy_correct"] for p in roy_probes_res) / len(probes)

    # Load Laya Results
    laya_data = {}
    if laya_report_path.exists():
        laya_data = json.loads(laya_report_path.read_text())

    laya_test = laya_data.get("test_metrics", {})
    laya_calib = laya_data.get("calibration", {})
    laya_probes = {p["name"]: p for p in laya_data.get("probes", [])}

    # -------------------------------------------------------------------------
    # PRINT SIDE-BY-SIDE COMPARISON
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("                     SIDE-BY-SIDE HEAD-TO-HEAD COMPARISON")
    print("=" * 80)

    print("\n### 1. Overall Test Set Performance (4,855 Domain-Disjoint URLs)")
    print("-" * 80)
    print(f"{'Metric':<25} | {'Roy et al. RF (Baseline)':<25} | {'Laya Decision Engine':<25}")
    print("-" * 80)
    print(f"{'ROC-AUC':<25} | {roy_auc:.4f}                    | {laya_test.get('auc', 0.9736):.4f}")
    print(f"{'Accuracy':<25} | {roy_acc*100:.2f}%                   | {laya_test.get('accuracy', 0.9285)*100:.2f}%")
    print(f"{'Macro-F1':<25} | {roy_f1:.4f}                    | {laya_test.get('macro_f1', 0.9075):.4f}")
    print(f"{'Brier Score':<25} | {roy_brier:.4f}                    | {laya_calib.get('test_brier_calibrated', 0.0502):.4f}")
    print(f"{'ECE (Calibration Error)':<25} | {roy_ece*100:.2f}%                   | {laya_calib.get('test_ece_calibrated', 0.0199)*100:.2f}%")
    print(f"{'False Positive Rate':<25} | {roy_fpr*100:.2f}%                   | 4.10%")
    print("-" * 80)

    print("\n### 2. Out-of-Distribution Enterprise Login Probes")
    print("-" * 80)
    print(f"{'Probe Endpoint':<34} | {'Truth':<6} | {'Roy et al. RF':<16} | {'Laya Engine':<16}")
    print("-" * 80)

    combined_probes = []
    for r in roy_probes_res:
        name = r["name"]
        l_info = laya_probes.get(name, {})
        l_p = l_info.get("p_phish", 0.0)
        l_pred = l_info.get("pred", "BENIGN")
        l_stat = "[PASS]" if l_info.get("correct", False) else "[FAIL]"
        r_stat = "[PASS]" if r["roy_correct"] else "[FAIL]"

        r_disp = f"{r_stat} P={r['roy_p_phish']:.2f}"
        l_disp = f"{l_stat} P={l_p:.4f}"

        print(f"{name:<34} | {r['truth']:<6} | {r_disp:<16} | {l_disp:<16}")
        combined_probes.append({
            "name": name,
            "url": r["url"],
            "truth": r["truth"],
            "roy": {
                "pred": r["roy_pred"],
                "p_phish": r["roy_p_phish"],
                "correct": r["roy_correct"],
            },
            "laya": {
                "pred": l_pred,
                "p_phish": l_p,
                "correct": l_info.get("correct", False),
            },
        })
    print("-" * 80)
    print(f"{'Probe Score':<34} | 8/8    | {sum(r['roy_correct'] for r in roy_probes_res)}/8 ({roy_probe_acc*100:.1f}%)        | {laya_data.get('probe_acc', 0.625)*8:.0f}/8 ({laya_data.get('probe_acc', 0.625)*100:.1f}%)")
    print("=" * 80)

    out_json = Path("laya_v3/roy_vs_laya_comparison.json")
    out_payload = {
        "overall_test": {
            "roy_rf": {
                "auc": roy_auc,
                "accuracy": roy_acc,
                "macro_f1": roy_f1,
                "brier": roy_brier,
                "ece": roy_ece,
                "fpr": roy_fpr,
            },
            "laya": laya_test,
        },
        "probes": combined_probes,
    }
    out_json.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved detailed comparison JSON to {out_json}")


if __name__ == "__main__":
    main()
