"""modal_eval.py - Cloud GPU Evaluation & Calibration Runner for Laya V3.

Runs inference over val and test splits, fits all 7 calibrators, computes conformal
prediction bands, and audits OOD probes on NVIDIA L40S in ~60 seconds.
"""
import os
import json
from pathlib import Path
import modal

app = modal.App("laya-v3-eval")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "transformers>=4.40.0",
        "pandas>=2.0.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "tldextract>=5.1.0",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.23.0",
    )
    .add_local_dir(
        "laya_v3",
        remote_path="/root/laya_v3",
        ignore=["*.rar", "*.parquet", "*.pdf", "*.typ", "*.bib", "cache/*", "__pycache__/*"],
    )
)

volume = modal.Volume.from_name("laya-v3-weights", create_if_missing=True)


@app.function(
    gpu="L40S",
    image=image,
    volumes={"/weights": volume},
    timeout=600,
)
def remote_eval(val_parquet_bytes: bytes, test_parquet_bytes: bytes):
    import sys
    import torch
    import numpy as np
    import pandas as pd
    from io import BytesIO
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from huggingface_hub import snapshot_download

    sys.path.append("/root/laya_v3")
    import train_v3 as tr
    import calibration as cal
    import urlprep as up

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation running on: {device}")

    # 1. Download base architecture snapshot
    base_dir = Path(
        snapshot_download(
            "convaiinnovations/laya",
            allow_patterns=["encoder/*", "tokenizer/*"],
        )
    )
    tok = AutoTokenizer.from_pretrained(str(base_dir / "tokenizer"))
    ecfg = AutoConfig.from_pretrained(str(base_dir / "encoder"))
    encoder = AutoModel.from_config(ecfg)
    model = tr.DecisionModel(encoder, head_layers=2).to(device)

    # 2. Load trained checkpoint from persistent volume
    ckpt_path = Path("/weights/laya_v3_output/best_laya_v3_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    sd = torch.load(str(ckpt_path), map_location="cpu")
    weights = sd.get("model_state_dict", sd)
    model.load_state_dict(weights, strict=True)
    model.eval()
    print(f"Successfully loaded trained checkpoint from {ckpt_path} (step {sd.get('global_step', 'N/A')})")

    # 3. Load Parquets
    df_val = pd.read_parquet(BytesIO(val_parquet_bytes))
    df_test = pd.read_parquet(BytesIO(test_parquet_bytes))
    print(f"Loaded {len(df_val):,} val URLs and {len(df_test):,} test URLs")

    def run_inference(urls: list, labels: list, batch_size: int = 128):
        logits_a = []
        logits_b = []
        with torch.no_grad():
            for i in range(0, len(urls), batch_size):
                b_urls = urls[i : i + batch_size]
                f_a = tr.collate_order_batch(tok, b_urls, [0, 1])
                f_b = tr.collate_order_batch(tok, b_urls, [1, 0])

                t_a = {k: v.to(device) for k, v in f_a.items()}
                t_b = {k: v.to(device) for k, v in f_b.items()}

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z_a = model(**t_a)
                    z_b = model(**t_b)

                logits_a.append(z_a.float().cpu().numpy())
                logits_b.append(z_b.float().cpu().numpy())

        la = np.concatenate(logits_a, axis=0)
        lb = np.concatenate(logits_b, axis=0)
        return la, lb

    print("Running inference on validation set (7,467 URLs)...")
    val_la, val_lb = run_inference(df_val["url"].tolist(), df_val["label"].tolist())

    print("Running inference on test set (4,855 URLs)...")
    test_la, test_lb = run_inference(df_test["url"].tolist(), df_test["label"].tolist())

    # 4. Save npz files to volume
    out_dir = Path("/weights/laya_v3_output")
    np.savez_compressed(
        out_dir / "val_logits.npz",
        url=df_val["url"].to_numpy(),
        label=df_val["label"].to_numpy(),
        logits=val_la,
        logits_b=val_lb,
    )
    np.savez_compressed(
        out_dir / "test_logits.npz",
        url=df_test["url"].to_numpy(),
        label=df_test["label"].to_numpy(),
        logits=test_la,
        logits_b=test_lb,
    )

    # 5. Compute Raw Test Metrics
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, brier_score_loss, roc_curve

    def eval_raw(la, lb, y):
        # Canonical order: slot 0=legit, slot 1=phish -> margin z = slot 1 - slot 0
        z_a = la[:, 1] - la[:, 0]
        # Flipped order: slot 0=phish, slot 1=legit -> margin z = slot 0 - slot 1
        z_b = lb[:, 0] - lb[:, 1]
        z_mean = (z_a + z_b) / 2.0
        p_phish = 1.0 / (1.0 + np.exp(-z_mean))
        y_pred = (p_phish >= 0.5).astype(int)

        auc = float(roc_auc_score(y, p_phish))
        f1 = float(f1_score(y, y_pred, average="macro"))
        acc = float(accuracy_score(y, y_pred))
        brier = float(brier_score_loss(y, p_phish))

        fpr_arr, tpr_arr, thresh = roc_curve(y, p_phish)
        # FPR at 99% TPR
        idx_99 = np.searchsorted(tpr_arr, 0.99)
        fpr_at_99 = float(fpr_arr[min(idx_99, len(fpr_arr) - 1)])

        # Permutation order gap
        p_a = 1.0 / (1.0 + np.exp(-z_a))
        p_b = 1.0 / (1.0 + np.exp(-z_b))
        gap = float(np.mean(np.abs(p_a - p_b)))

        return {
            "auc": auc,
            "macro_f1": f1,
            "accuracy": acc,
            "brier": brier,
            "fpr_at_99_tpr": fpr_at_99,
            "position_gap": gap,
            "p_phish": p_phish,
            "z_mean": z_mean,
        }

    val_res = eval_raw(val_la, val_lb, df_val["label"].to_numpy())
    test_res = eval_raw(test_la, test_lb, df_test["label"].to_numpy())

    print(f"\n--- In-Distribution Test Metrics ({len(df_test):,} URLs) ---")
    print(f"ROC-AUC:       {test_res['auc']:.5f}")
    print(f"Macro-F1:      {test_res['macro_f1']:.5f}")
    print(f"Accuracy:      {test_res['accuracy']*100:.2f}%")
    print(f"Brier Score:   {test_res['brier']:.5f}")
    print(f"FPR @ 99% TPR: {test_res['fpr_at_99_tpr']*100:.2f}%")
    print(f"Order Gap:     {test_res['position_gap']:.5f}")

    # 6. Fit Post-Hoc Calibrators
    print("\n--- Fitting 7 Calibrators on Val Set ---")
    tld_freq = cal.build_tld_freq(df_val["url"].tolist())
    val_domains = [up.host_parts(up.canonicalize(u).host)[1] for u in df_val["url"].tolist()]
    val_feats = cal.cal_features(df_val["url"].tolist(), tld_freq)
    zv = val_res["z_mean"]
    yv = df_val["label"].to_numpy().astype(int)

    best_cal_kind, cv_table = cal.select_by_grouped_cv(
        zv, yv, val_feats, val_domains, tld_freq, kinds=cal.DEFAULT_KINDS
    )
    print(f"Best Calibrator selected by domain-grouped CV: {best_cal_kind}")

    calibrator = cal.fit_calibrator(best_cal_kind, zv, yv, val_feats, tld_freq)
    pv_cal = calibrator.proba(zv, val_feats)
    calibrator.band = cal.fit_abstain(pv_cal, yv, max_fpr=0.01, max_fnr=0.05)
    calibrator.conformal = cal.fit_conformal(pv_cal, yv, alpha=0.05)

    # Evaluate calibration on test set
    zt = test_res["z_mean"]
    yt = df_test["label"].to_numpy().astype(int)
    test_feats = cal.cal_features(df_test["url"].tolist(), tld_freq)
    pt_cal = calibrator.proba(zt, test_feats)

    ece_uncal = float(cal.ece(test_res["p_phish"], yt))
    ece_cal = float(cal.ece(pt_cal, yt))
    brier_cal = float(brier_score_loss(yt, pt_cal))

    # Conformal coverage on test
    d_band = cal.decision_report(cal.abstain_decisions(pt_cal, calibrator.band), yt)
    d_cf = cal.decision_report(cal.conformal_sets(pt_cal, calibrator.conformal), yt)
    in1 = float(((1 - pt_cal) <= calibrator.conformal["q1"])[yt == 1].mean())
    in0 = float((pt_cal <= calibrator.conformal["q0"])[yt == 0].mean())

    calib_summary = {
        "best_calibrator": best_cal_kind,
        "temperature_global": float(calibrator.T_global),
        "test_ece_uncalibrated": ece_uncal,
        "test_ece_calibrated": ece_cal,
        "test_brier_calibrated": brier_cal,
        "abstain_band": calibrator.band,
        "conformal_q0": float(calibrator.conformal["q0"]),
        "conformal_q1": float(calibrator.conformal["q1"]),
        "conformal_coverage": {"phishing": in1, "legit": in0},
        "band_test_report": d_band,
        "conformal_test_report": d_cf,
    }

    # 7. Evaluate 8 Critical OOD Probes
    print("\n--- Out-of-Distribution Critical Probes ---")
    probes = [
        ("accounts.google.com/ServiceLogin", "https://accounts.google.com/ServiceLogin", 0),
        ("github.com/torvalds/linux/commit", "https://github.com/torvalds/linux/commit/80b551db8f8046", 0),
        ("paypal.com/signin?returnUri=...", "https://www.paypal.com/signin?returnUri=%2Fmyaccount%2Fsummary", 0),
        ("docs.aws.amazon.com/s3/index.html", "https://docs.aws.amazon.com/s3/index.html", 0),
        ("appleid.apple.com/sign-in", "https://appleid.apple.com/sign-in", 0),
        ("paypal.com.account-notice.top", "https://paypal.com.account-verification-notice.top/login.php", 1),
        ("http://192.168.1.1:8080/bank", "http://192.168.1.1:8080/secure/bank/index.html", 1),
        ("https://qrco.de/bf6TbJSjcnak", "https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc", 1),
    ]

    probe_results = []
    with torch.no_grad():
        for name, u, y_true in probes:
            f_a = tr.collate_order_batch(tok, [u], [0, 1])
            f_b = tr.collate_order_batch(tok, [u], [1, 0])
            t_a = {k: v.to(device) for k, v in f_a.items()}
            t_b = {k: v.to(device) for k, v in f_b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                za = model(**t_a)
                zb = model(**t_b)
            p_a = torch.softmax(za, dim=-1)[0, 1].item()
            p_b = torch.softmax(zb, dim=-1)[0, 0].item()
            p_mean = (p_a + p_b) / 2.0
            pred = 1 if p_mean >= 0.5 else 0
            correct = (pred == y_true)
            probe_results.append({
                "name": name,
                "url": u,
                "truth": "PHISH" if y_true == 1 else "BENIGN",
                "pred": "PHISH" if pred == 1 else "BENIGN",
                "p_phish": float(p_mean),
                "correct": bool(correct),
            })
            status = "PASS [OK]" if correct else "FAIL [X]"
            print(f"  [{status}] {name:<35} | True: {'PHISH' if y_true == 1 else 'BENIGN':<6} | P(phish)={p_mean:.4f}")

    probe_acc = sum(p["correct"] for p in probe_results) / len(probe_results)
    print(f"OOD Probe Score: {sum(p['correct'] for p in probe_results)}/{len(probe_results)} ({probe_acc*100:.1f}%)")

    final_payload = {
        "val_metrics": {k: float(v) for k, v in val_res.items() if k not in ("p_phish", "z_mean")},
        "test_metrics": {k: float(v) for k, v in test_res.items() if k not in ("p_phish", "z_mean")},
        "calibration": calib_summary,
        "probes": probe_results,
        "probe_acc": probe_acc,
    }

    (out_dir / "evaluation_report.json").write_text(json.dumps(final_payload, indent=2))
    volume.commit()
    print("Evaluation complete. Results committed to Modal volume.")
    return final_payload


@app.local_entrypoint()
def main():
    val_file = Path("laya_v3/english_val_v3.parquet")
    test_file = Path("laya_v3/english_test_v3.parquet")

    print(f"Reading {val_file} ({val_file.stat().st_size / 1e6:.1f} MB)...")
    val_bytes = val_file.read_bytes()

    print(f"Reading {test_file} ({test_file.stat().st_size / 1e6:.1f} MB)...")
    test_bytes = test_file.read_bytes()

    print("Launching evaluation & calibration pipeline on Modal GPU (L40S)...")
    res = remote_eval.remote(val_bytes, test_bytes)

    out_file = Path("laya_v3/evaluation_report.json")
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Saved local evaluation report to {out_file}")
