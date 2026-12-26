"""demo.py - Interactive Live Inference using trained Laya PhreshPhish Model.
Run:
    python demo.py "https://accounts.google.com/ServiceLogin"
or simply:
    python demo.py
"""
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoConfig, AutoModel
from huggingface_hub import snapshot_download

# Import Laya architecture
sys.path.append(str(Path(__file__).parent / "laya_v3"))
import train_v3 as tr


def load_laya_model(checkpoint_path="laya_v3/output/best_laya_phreshphish_h100.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Laya Decision Engine on {device}...")

    try:
        base_dir = Path(
            snapshot_download(
                "convaiinnovations/laya",
                allow_patterns=["encoder/*", "tokenizer/*"],
                local_files_only=True,
            )
        )
    except Exception:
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

    sd = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()
    print("Model loaded successfully.\n")
    return model, tok, device


def predict_url(url, model, tok, device):
    with torch.no_grad():
        # Dual-order permutation test
        f_a = tr.collate_order_batch(tok, [url], [0, 1])
        f_b = tr.collate_order_batch(tok, [url], [1, 0])
        t_a = {k: v.to(device) for k, v in f_a.items()}
        t_b = {k: v.to(device) for k, v in f_b.items()}
        za = model(**t_a)
        zb = model(**t_b)
        p_a = torch.softmax(za, dim=-1)[0, 1].item()
        p_b = torch.softmax(zb, dim=-1)[0, 0].item()
        p_phish = (p_a + p_b) / 2.0
        p_benign = 1.0 - p_phish
        decision = "PHISHING" if p_phish >= 0.5 else "BENIGN"
        confidence = p_phish if p_phish >= 0.5 else p_benign
        return {
            "url": url,
            "decision": decision,
            "confidence": confidence,
            "p_phish": p_phish,
            "p_benign": p_benign,
            "order_gap": abs(p_a - p_b),
        }


def main():
    ckpt = Path("laya_v3/output/best_laya_phreshphish_h100.pt")
    if not ckpt.exists():
        print(f"Error: checkpoint {ckpt} not found!")
        return

    model, tok, device = load_laya_model(str(ckpt))

    if len(sys.argv) > 1:
        test_urls = sys.argv[1:]
    else:
        test_urls = [
            "https://accounts.google.com/ServiceLogin",
            "https://appleid.apple.com/sign-in",
            "https://github.com/torvalds/linux/commit/80b551db8f8046",
            "http://paypal.com.account-verification-notice.top/login.php",
            "https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc",
            "http://192.168.1.1:8080/secure/bank/index.html",
        ]

    print("=" * 80)
    print(f"{'URL':<50} | {'DECISION':<8} | {'CONFIDENCE':<10} | {'P(PHISH)':<8}")
    print("=" * 80)
    for u in test_urls:
        res = predict_url(u, model, tok, device)
        u_disp = u if len(u) <= 48 else u[:45] + "..."
        print(f"{u_disp:<50} | {res['decision']:<8} | {res['confidence']*100:6.2f}%    | {res['p_phish']:6.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
