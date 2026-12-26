import time
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class DecisionModel(nn.Module):
    def __init__(self, encoder, head_layers=2):
        super().__init__()
        self.encoder = encoder
        d = int(getattr(encoder.config, "hidden_size", 1024))
        layer = nn.TransformerEncoderLayer(d, max(1, d // 64), 4 * d, 0.1, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False)
        self.type_emb = nn.Embedding(3, d)
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer_lin1 = nn.Linear(d, d)
        self.scorer_act = nn.GELU()
        self.scorer_lin2 = nn.Linear(d, 1)

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            h = self.head(h, src_key_padding_mask=~attention_mask.bool())
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        m = self.scorer_norm(m)
        m = self.scorer_act(self.scorer_lin1(m))
        logits = self.scorer_lin2(m).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)


def build_seq(tok, url, order):
    opts = ["legitimate", "phishing"]
    h_text = "choice question: Is this URL legitimate or phishing?"
    head_ids = tok(h_text, add_special_tokens=False)["input_ids"]
    opt_ids = [[tok.mask_token_id] + tok(" " + opts[i], add_special_tokens=False, truncation=True, max_length=48)["input_ids"] for i in order]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    room = max(0, 512 - len(ids) - 1)
    u_ids = tok(url.replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"][:room]
    return (ids + u_ids + [tok.sep_token_id])[:512], markers


def predict_symmetrized(model, tok, url, temp, device):
    # Order A: [0: legitimate, 1: phishing]
    ids_a, m_a = build_seq(tok, url, [0, 1])
    # Order B: [1: phishing, 0: legitimate]
    ids_b, m_b = build_seq(tok, url, [1, 0])

    b_a = (torch.tensor([ids_a], device=device),
           torch.ones((1, len(ids_a)), dtype=torch.long, device=device),
           torch.tensor([m_a], device=device),
           torch.ones((1, 2), dtype=torch.bool, device=device),
           torch.zeros((1,), dtype=torch.long, device=device))

    b_b = (torch.tensor([ids_b], device=device),
           torch.ones((1, len(ids_b)), dtype=torch.long, device=device),
           torch.tensor([m_b], device=device),
           torch.ones((1, 2), dtype=torch.bool, device=device),
           torch.zeros((1,), dtype=torch.long, device=device))

    with torch.no_grad():
        out_a = model(*b_a)  # logits for [legit, phish]
        p_a = torch.softmax(out_a / temp, -1)[0, 1].item()  # phish is index 1

        out_b = model(*b_b)  # logits for [phish, legit]
        p_b = torch.softmax(out_b / temp, -1)[0, 0].item()  # phish is index 0

    p_phish = (p_a + p_b) / 2.0
    pos_gap = abs(p_a - p_b)
    pred_label = 1 if p_phish > 0.50 else 0
    pred_name = "PHISHING" if pred_label == 1 else "BENIGN"
    conf = max(p_phish, 1.0 - p_phish) * 100.0
    return pred_name, pred_label, conf, p_phish, pos_gap


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device.type.upper()}")

    # Find base tokenizer & config
    hf = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
    snaps = list(hf.glob("*")) if hf.exists() else []
    if not snaps:
        raise FileNotFoundError("Base Laya cache not found")
    base_dir = snaps[0]

    tok_dir = base_dir / "tokenizer" if (base_dir / "tokenizer").exists() else base_dir
    enc_dir = base_dir / "encoder" if (base_dir / "encoder").exists() else base_dir
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    ecfg = AutoConfig.from_pretrained(str(enc_dir))

    # Initialize model
    enc = AutoModel.from_config(ecfg)
    model = DecisionModel(enc).to(device)

    # Load weights
    ckpt_path = Path("laya_v2_output/best_laya_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found")

    print(f"Loading checkpoint from: {ckpt_path.resolve()}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    temp = float(ckpt.get("temperature", 3.208))
    print(f"Checkpoint Metadata: Epoch={ckpt.get('epoch')}, Saved Acc={ckpt.get('accuracy')}%, Phish Recall={ckpt.get('phish_recall')}%, Calibrated Temp={temp:.4f}\n")
    model.eval()

    # Sample dataset URLs
    df_eng = pd.read_parquet("data/processed/english_test.parquet")
    
    # 10 diverse Benign from Tranco
    df_benign = df_eng[df_eng["label"] == 0].sample(n=10, random_state=42)
    # 10 diverse Phishing from PhishTank
    df_phish = df_eng[df_eng["label"] == 1].sample(n=10, random_state=42)

    # Combine test sample
    samples = []
    for _, r in df_benign.iterrows():
        samples.append({"url": r["url"], "true_label": 0, "true_name": "BENIGN", "source": r["source"]})
    for _, r in df_phish.iterrows():
        samples.append({"url": r["url"], "true_label": 1, "true_name": "PHISHING", "source": r["source"]})

    # Add 4 multilingual samples (URLhaus, CERT.PL, JPCERT) if available
    df_multi_path = Path("data/processed/multilingual_test.parquet")
    if df_multi_path.exists():
        df_multi = pd.read_parquet(df_multi_path)
        for src in ["cert_pl", "jpcert", "urlhaus"]:
            sub = df_multi[df_multi["source"] == src]
            if not sub.empty:
                r = sub.sample(n=1, random_state=42).iloc[0]
                samples.append({"url": r["url"], "true_label": 1, "true_name": "PHISHING", "source": f"multi:{src}"})

    results = []
    print(f"Evaluating {len(samples)} URLs directly from dataset test splits...\n")
    start_time = time.time()

    for idx, s in enumerate(samples, 1):
        t0 = time.time()
        pred_name, pred_label, conf, p_phish, pos_gap = predict_symmetrized(model, tok, s["url"], temp, device)
        elapsed_ms = (time.time() - t0) * 1000.0
        is_correct = (pred_label == s["true_label"])
        results.append({
            "idx": idx,
            "url": s["url"],
            "source": s["source"],
            "true_name": s["true_name"],
            "true_label": s["true_label"],
            "pred_name": pred_name,
            "pred_label": pred_label,
            "conf": conf,
            "p_phish": p_phish,
            "pos_gap": pos_gap,
            "correct": is_correct,
            "latency_ms": elapsed_ms
        })

    total_time = time.time() - start_time

    # Print Detailed Table
    print("=" * 115)
    print(f"{'#':<3} | {'URL':<42} | {'SRC':<12} | {'TRUE':<8} | {'PREDICTED':<10} | {'CONF':<6} | {'P(PHISH)':<8} | {'STATUS'}")
    print("=" * 115)

    for r in results:
        disp_url = r["url"] if len(r["url"]) <= 41 else r["url"][:38] + "..."
        status = "[CORRECT]" if r["correct"] else "[ERROR]  "
        print(f"{r['idx']:<3} | {disp_url:<42} | {r['source']:<12} | {r['true_name']:<8} | {r['pred_name']:<10} | {r['conf']:>5.1f}% | {r['p_phish']:>7.4f} | {status}")

    print("=" * 115)

    # Metrics computation
    total = len(results)
    correct_count = sum(1 for r in results if r["correct"])
    accuracy = (correct_count / total) * 100.0

    benign_total = sum(1 for r in results if r["true_label"] == 0)
    benign_correct = sum(1 for r in results if r["true_label"] == 0 and r["correct"])
    benign_acc = (benign_correct / benign_total * 100.0) if benign_total > 0 else 0.0
    fpr = ((benign_total - benign_correct) / benign_total * 100.0) if benign_total > 0 else 0.0

    phish_total = sum(1 for r in results if r["true_label"] == 1)
    phish_correct = sum(1 for r in results if r["true_label"] == 1 and r["correct"])
    phish_recall = (phish_correct / phish_total * 100.0) if phish_total > 0 else 0.0
    fnr = ((phish_total - phish_correct) / phish_total * 100.0) if phish_total > 0 else 0.0

    avg_pos_gap = sum(r["pos_gap"] for r in results) / total
    avg_latency = (total_time / total) * 1000.0

    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"Total Evaluated Sample Size : {total} URLs (Benign: {benign_total}, Phishing: {phish_total})")
    print(f"Overall Accuracy            : {accuracy:.2f}% ({correct_count}/{total})")
    print(f"Phishing Recall (TPR)       : {phish_recall:.2f}% ({phish_correct}/{phish_total})")
    print(f"Benign Specificity (TNR)    : {benign_acc:.2f}% ({benign_correct}/{benign_total})")
    print(f"False Positive Rate (FPR)   : {fpr:.2f}% ({benign_total - benign_correct}/{benign_total})")
    print(f"False Negative Rate (FNR)   : {fnr:.2f}% ({phish_total - phish_correct}/{phish_total})")
    print(f"Mean Option Position Gap    : {avg_pos_gap:.5f} (Invariance threshold: < 0.01)")
    print(f"Average Inference Latency   : {avg_latency:.1f} ms/URL (CPU, 2-pass symmetrized)")
    print(f"Total Elapsed Time          : {total_time:.2f} s")


if __name__ == "__main__":
    main()
