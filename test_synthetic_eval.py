import time
from pathlib import Path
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
    ids_a, m_a = build_seq(tok, url, [0, 1])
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
        out_a = model(*b_a)
        p_a = torch.softmax(out_a / temp, -1)[0, 1].item()

        out_b = model(*b_b)
        p_b = torch.softmax(out_b / temp, -1)[0, 0].item()

    p_phish = (p_a + p_b) / 2.0
    pos_gap = abs(p_a - p_b)
    pred_label = 1 if p_phish > 0.50 else 0
    pred_name = "PHISHING" if pred_label == 1 else "BENIGN"
    conf = max(p_phish, 1.0 - p_phish) * 100.0
    return pred_name, pred_label, conf, p_phish, pos_gap


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device.type.upper()}")

    hf = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
    base_dir = list(hf.glob("*"))[0]

    tok_dir = base_dir / "tokenizer" if (base_dir / "tokenizer").exists() else base_dir
    enc_dir = base_dir / "encoder" if (base_dir / "encoder").exists() else base_dir
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    ecfg = AutoConfig.from_pretrained(str(enc_dir))

    enc = AutoModel.from_config(ecfg)
    model = DecisionModel(enc).to(device)

    ckpt_path = Path("laya_v2_output/best_laya_model.pt")
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    temp = float(ckpt.get("temperature", 3.2081))
    model.eval()

    test_cases = [
        # 5 Original (Legitimate) URLs
        {
            "url": "https://accounts.google.com/ServiceLogin",
            "type": "Original / Legitimate",
            "true_label": 0,
            "true_name": "BENIGN",
            "archetype": "Authentication Endpoint (Deep Path)"
        },
        {
            "url": "https://docs.python.org/3/library/urllib.parse.html",
            "type": "Original / Legitimate",
            "true_label": 0,
            "true_name": "BENIGN",
            "archetype": "Technical Documentation (Multi-depth Subpath)"
        },
        {
            "url": "https://azure.microsoft.com/en-us/pricing/",
            "type": "Original / Legitimate",
            "true_label": 0,
            "true_name": "BENIGN",
            "archetype": "Enterprise Portal Subdomain"
        },
        {
            "url": "https://www.paypal.com/us/home",
            "type": "Original / Legitimate",
            "true_label": 0,
            "true_name": "BENIGN",
            "archetype": "Financial Service Homepage"
        },
        {
            "url": "https://www.ebay.com/itm/285492819283",
            "type": "Original / Legitimate",
            "true_label": 0,
            "true_name": "BENIGN",
            "archetype": "E-Commerce Item Directory"
        },

        # 5 Synthetic Phishing URLs (Crafted Out-of-Distribution Threat Archetypes)
        {
            "url": "http://paypal-security-verification-center.com/signin/webscr.php",
            "type": "Synthetic Phishing",
            "true_label": 1,
            "true_name": "PHISHING",
            "archetype": "Hyphenated Brand Typosquat + Legacy Script Path"
        },
        {
            "url": "https://netflix.account-verification-support.site/login/",
            "type": "Synthetic Phishing",
            "true_label": 1,
            "true_name": "PHISHING",
            "archetype": "Cheap TLD (.site) + Subdomain Impersonation"
        },
        {
            "url": "https://storage.googleapis.com.accounts-security-verify.top/auth/update.html",
            "type": "Synthetic Phishing",
            "true_label": 1,
            "true_name": "PHISHING",
            "archetype": "Deceptive FQDN Prefix + Suspicious TLD (.top)"
        },
        {
            "url": "http://chase-online-secure-banking-alert.xyz/personal/logon",
            "type": "Synthetic Phishing",
            "true_label": 1,
            "true_name": "PHISHING",
            "archetype": "Financial Lure + Insecure HTTP + .xyz TLD"
        },
        {
            "url": "https://login.microsoftonline.com-auth-portal.workers.dev/oauth2/authorize",
            "type": "Synthetic Phishing",
            "true_label": 1,
            "true_name": "PHISHING",
            "archetype": "Cloud Serverless Worker Abuse (.workers.dev)"
        }
    ]

    print("Evaluating 10 Test URLs (5 Legitimate, 5 Synthetic Phishing)...\n")
    results = []
    t_start = time.time()

    for idx, tc in enumerate(test_cases, 1):
        t0 = time.time()
        pred_name, pred_label, conf, p_phish, pos_gap = predict_symmetrized(model, tok, tc["url"], temp, device)
        elapsed_ms = (time.time() - t0) * 1000.0
        is_correct = (pred_label == tc["true_label"])
        results.append({
            "idx": idx,
            "url": tc["url"],
            "type": tc["type"],
            "archetype": tc["archetype"],
            "true_name": tc["true_name"],
            "true_label": tc["true_label"],
            "pred_name": pred_name,
            "pred_label": pred_label,
            "conf": conf,
            "p_phish": p_phish,
            "pos_gap": pos_gap,
            "correct": is_correct,
            "latency_ms": elapsed_ms
        })

    total_time = time.time() - t_start

    print("=" * 120)
    print(f"{'#':<2} | {'TYPE':<20} | {'TRUE':<8} | {'PRED':<8} | {'CONF':<6} | {'P(PHISH)':<8} | {'STATUS':<9} | {'URL'}")
    print("=" * 120)
    for r in results:
        status = "[CORRECT]" if r["correct"] else "[ERROR]  "
        print(f"{r['idx']:<2} | {r['type']:<20} | {r['true_name']:<8} | {r['pred_name']:<8} | {r['conf']:>5.1f}% | {r['p_phish']:>7.4f} | {status:<9} | {r['url']}")
    print("=" * 120)

    # Metrics
    total = len(results)
    correct_count = sum(1 for r in results if r["correct"])
    accuracy = (correct_count / total) * 100.0

    benign_total = sum(1 for r in results if r["true_label"] == 0)
    benign_correct = sum(1 for r in results if r["true_label"] == 0 and r["correct"])

    phish_total = sum(1 for r in results if r["true_label"] == 1)
    phish_correct = sum(1 for r in results if r["true_label"] == 1 and r["correct"])

    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"Total Evaluated Sample Size : {total} URLs (5 Legitimate, 5 Synthetic Phishing)")
    print(f"Overall Accuracy            : {accuracy:.2f}% ({correct_count}/{total})")
    print(f"Phishing Recall (TPR)       : {(phish_correct / phish_total * 100.0):.2f}% ({phish_correct}/{phish_total})")
    print(f"Benign Specificity (TNR)    : {(benign_correct / benign_total * 100.0):.2f}% ({benign_correct}/{benign_total})")
    print(f"Mean Option Position Gap    : {(sum(r['pos_gap'] for r in results) / total):.5f}")
    print(f"Total Execution Time        : {total_time:.2f} s")


if __name__ == "__main__":
    main()
