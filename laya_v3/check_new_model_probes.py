"""check_new_model_probes.py - Verify critical enterprise probes on the new H100 PhreshPhish model.
"""
from pathlib import Path
import json
import modal

app = modal.App("laya-phreshphish-probe-audit")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.45.0",
        "pandas>=2.0.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.3.0",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.25.0",
    )
    .add_local_dir(
        "laya_v3",
        remote_path="/root/laya_v3",
        ignore=["*.rar", "*.pdf", "*.typ", "*.bib", "cache/*", "__pycache__/*"],
    )
)

volume = modal.Volume.from_name("laya-phreshphish-weights")


@app.function(
    gpu="T4",
    image=image,
    volumes={"/weights": volume},
    timeout=300,
)
def evaluate_probes():
    import sys
    import json
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from huggingface_hub import snapshot_download

    sys.path.append("/root/laya_v3")
    import train_v3 as tr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running probe evaluation on: {device}")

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

    ckpt_path = Path("/weights/laya_phreshphish_h100/best_laya_phreshphish_h100.pt")
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()

    probes = [
        ("accounts.google.com/ServiceLogin", "https://accounts.google.com/ServiceLogin", 0),
        ("appleid.apple.com/sign-in", "https://appleid.apple.com/sign-in", 0),
        ("github.com/torvalds/linux/commit", "https://github.com/torvalds/linux/commit/80b551db8f8046", 0),
        ("paypal.com/signin?returnUri=...", "https://www.paypal.com/signin?returnUri=%2Fmyaccount%2Fsummary", 0),
        ("docs.aws.amazon.com/s3/index.html", "https://docs.aws.amazon.com/s3/index.html", 0),
        ("paypal.com.account-verification-notice.top", "https://paypal.com.account-verification-notice.top/login.php", 1),
        ("qrco.de/bf6TbJSjcnaksmcwe4iwefoSc", "https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc", 1),
        ("http://192.168.1.1:8080/bank", "http://192.168.1.1:8080/secure/bank/index.html", 1),
    ]

    results = []
    print("\n--- Out-of-Distribution Enterprise Probes (PhreshPhish 4x H100 Model) ---")
    with torch.no_grad():
        for name, u, y_true in probes:
            f_a = tr.collate_order_batch(tok, [u], [0, 1])
            f_b = tr.collate_order_batch(tok, [u], [1, 0])
            t_a = {k: v.to(device) for k, v in f_a.items()}
            t_b = {k: v.to(device) for k, v in f_b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                za = model(**t_a)
                zb = model(**t_b)
            p_a = torch.softmax(za, dim=-1)[0, 1].item()
            p_b = torch.softmax(zb, dim=-1)[0, 0].item()
            p_mean = (p_a + p_b) / 2.0
            pred = 1 if p_mean >= 0.5 else 0
            correct = (pred == y_true)
            status = "PASS [OK]" if correct else "FAIL [X]"
            true_label = "PHISH" if y_true == 1 else "BENIGN"
            pred_label = "PHISH" if pred == 1 else "BENIGN"
            print(f"  [{status}] {name:<42} | True: {true_label:<6} | Pred: {pred_label:<6} | P(phish)={p_mean:.6f}")
            results.append({
                "name": name,
                "url": u,
                "truth": true_label,
                "pred": pred_label,
                "p_phish": float(p_mean),
                "correct": bool(correct),
            })

    acc = sum(r["correct"] for r in results) / len(results)
    print(f"\nOverall Probe Accuracy: {sum(r['correct'] for r in results)}/{len(results)} ({acc*100:.1f}%)")
    return {"probe_accuracy": acc, "probes": results}


@app.local_entrypoint()
def main():
    res = evaluate_probes.remote()
    out = Path("laya_v3/phreshphish_probe_results.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved probe report to {out}")
