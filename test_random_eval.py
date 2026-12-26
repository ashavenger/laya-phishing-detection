import sys
from pathlib import Path
import json
import torch
import pandas as pd
from transformers import AutoTokenizer
from safetensors.torch import load_file

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, "A:/New folder (2)/laya_model")
from rl_common import build_model, proper_reward, build_sequence, collate_items, QTYPES

class MConFIGGradientCombiner:
    def __init__(self, beta=0.9, eps=1e-8):
        self.beta = beta
        self.eps = eps
        self.m_phish = None
        self.m_benign = None

    def step(self, g_active: torch.Tensor, is_phish_step: bool) -> torch.Tensor:
        if is_phish_step:
            if self.m_phish is None:
                self.m_phish = g_active.clone()
            else:
                self.m_phish = self.beta * self.m_phish + (1.0 - self.beta) * g_active
            g_cached = self.m_benign
        else:
            if self.m_benign is None:
                self.m_benign = g_active.clone()
            else:
                self.m_benign = self.beta * self.m_benign + (1.0 - self.beta) * g_active
            g_cached = self.m_phish

        if g_cached is None:
            return g_active

        g11 = torch.dot(self.m_phish, self.m_phish)
        g12 = torch.dot(self.m_phish, self.m_benign)
        g22 = torch.dot(self.m_benign, self.m_benign)

        det = (g11 + self.eps) * (g22 + self.eps) - g12 * g12
        w1 = ((g22 + self.eps) - g12) / (det + self.eps)
        w2 = ((g11 + self.eps) - g12) / (det + self.eps)

        u = w1 * self.m_phish + w2 * self.m_benign
        mean_norm = (self.m_phish.norm() + self.m_benign.norm()) / 2.0
        u = u * (mean_norm / (u.norm() + self.eps))
        return u

def evaluate_url(model, tok, url: str):
    qdef = {"t": "choice", "ins": "Is this URL legitimate or phishing?", "crit": {"legitimate": None, "phishing": None}}
    seq, markers = build_sequence(tok, url, qdef, 256, 64)
    item = {"ids": seq, "markers": markers, "qtype": QTYPES["choice"], "target": [0.5, 0.5], "label": 0, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "eval"}
    b = collate_items([[item]], tok.pad_token_id)
    with torch.no_grad():
        logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"], detach_encoder=True)
        probs = torch.softmax(logits, dim=-1)[0]
    return probs[0].item(), probs[1].item()

def main():
    model_dir = "A:/New folder (2)/laya_model"
    tok = AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer")
    qdef = {"t": "choice", "ins": "Is this URL legitimate or phishing?", "crit": {"legitimate": None, "phishing": None}}

    with open(f"{model_dir}/rl_agent_config.json") as f:
        cfg = json.load(f)
    model = build_model(cfg, encoder_dir=f"{model_dir}/encoder")
    model.load_state_dict(load_file(f"{model_dir}/model.safetensors"), strict=True)
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = False

    # 1. SHOW EXACT URL PASSING STRUCTURE
    sample_url = "https://livepage-ldgren.wixstudio.com/en-us"
    seq, markers = build_sequence(tok, sample_url, qdef, 256, 64)
    decoded_tokens = [tok.decode([tid]) for tid in seq]
    print("=== 1. EXACT TOKEN SEQUENCE PASSED INTO LAYA ===")
    print(f"URL: {sample_url}")
    print(f"Decoded Full Prompt: '{tok.decode(seq)}'")
    print(f"Option Marker Indices: {markers}")
    print(f"Marker 0 Token: '{tok.decode([seq[markers[0]]])}' -> corresponds to: 'legitimate'")
    print(f"Marker 1 Token: '{tok.decode([seq[markers[1]]])}' -> corresponds to: 'phishing'")
    print("================================================\n")

    # 2. SELECT 1 RANDOM PHISH AND 1 RANDOM BENIGN FROM TEST SET
    test_df = pd.read_parquet("A:/New folder (2)/url.pdf/data/processed/english_test.parquet")
    rand_phish = test_df[test_df["label"] == 1].sample(1, random_state=123).iloc[0]
    rand_benign = test_df[test_df["label"] == 0].sample(1, random_state=456).iloc[0]

    print("=== 2. RANDOM SAMPLES CHOSEN FOR EVALUATION ===")
    print(f"[RANDOM PHISH]  URL: {rand_phish['url']} | Domain: {rand_phish['domain']} | Source: {rand_phish['source']}")
    print(f"[RANDOM BENIGN] URL: {rand_benign['url']} | Domain: {rand_benign['domain']} | Source: {rand_benign['source']}")
    print("================================================\n")

    # Evaluate BEFORE training
    p_legit_phish_before, p_phish_phish_before = evaluate_url(model, tok, rand_phish["url"])
    p_legit_benign_before, p_phish_benign_before = evaluate_url(model, tok, rand_benign["url"])

    print("--- BASELINE ZERO-SHOT (BEFORE WEIGHT UPDATES) ---")
    print(f"Random Phish  -> Legitimate: {p_legit_phish_before*100:.2f}% | Phishing: {p_phish_phish_before*100:.2f}%")
    print(f"Random Benign -> Legitimate: {p_legit_benign_before*100:.2f}% | Phishing: {p_phish_benign_before*100:.2f}%\n")

    # 3. RUN 5 EPOCHS OF TRAINING ON THE MINI-BATCH
    train_df = pd.read_parquet("A:/New folder (2)/url.pdf/data/processed/english_train.parquet")
    batch_df = pd.concat([train_df[train_df["label"] == 1].head(4), train_df[train_df["label"] == 0].head(4)]).reset_index(drop=True)
    
    raw_items = []
    for _, row in batch_df.iterrows():
        s, m = build_sequence(tok, row["url"], qdef, 256, 64)
        t = [0.0, 0.0]
        t[int(row["label"])] = 1.0
        raw_items.append({"ids": s, "markers": m, "qtype": QTYPES["choice"], "target": t, "label": int(row["label"]), "episode": 0, "ep_step": 0, "ep_len": 1, "src": "train"})

    b = collate_items([raw_items], tok.pad_token_id)
    targets = torch.tensor([x["target"] for x in raw_items], dtype=torch.float32)
    labels = torch.tensor([x["label"] for x in raw_items], dtype=torch.long)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    combiner = MConFIGGradientCombiner()

    print("--- Running 5 Training Epochs ---")
    for epoch in range(1, 6):
        optimizer.zero_grad()
        logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"], detach_encoder=True)
        probs = torch.softmax(logits, dim=-1)
        rewards = proper_reward(probs, targets, b["qtype"], b["marker_mask"], w_sph=0.5)
        loss = -rewards.mean()
        loss.backward()

        params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        flat_g = torch.cat([p.grad.contiguous().view(-1) for p in params])
        is_phish_step = (epoch % 2 != 0)
        u_flat = combiner.step(flat_g, is_phish_step=is_phish_step)

        offset = 0
        for p in params:
            numel = p.numel()
            p.grad = u_flat[offset:offset+numel].view_as(p).clone()
            offset += numel

        optimizer.step()
        print(f"Epoch {epoch}/5 completed -> Loss: {loss.item():.4f}")

    # 4. EVALUATE AFTER TRAINING
    p_legit_phish_after, p_phish_phish_after = evaluate_url(model, tok, rand_phish["url"])
    p_legit_benign_after, p_phish_benign_after = evaluate_url(model, tok, rand_benign["url"])

    print("\n=== 3. RESULTS WITH UPDATED WEIGHTS ===")
    print("--- [RANDOM PHISHING URL] ---")
    print(f"URL: {rand_phish['url']}")
    print(f"Before: Phishing = {p_phish_phish_before*100:.2f}% | Legitimate = {p_legit_phish_before*100:.2f}%")
    print(f"After:  Phishing = {p_phish_phish_after*100:.2f}% | Legitimate = {p_legit_phish_after*100:.2f}%")
    print(f"Delta:  {'+' if (p_phish_phish_after - p_phish_phish_before) > 0 else ''}{(p_phish_phish_after - p_phish_phish_before)*100:.2f}% shift")

    print("\n--- [RANDOM BENIGN URL] ---")
    print(f"URL: {rand_benign['url']}")
    print(f"Before: Legitimate = {p_legit_benign_before*100:.2f}% | Phishing = {p_phish_benign_before*100:.2f}%")
    print(f"After:  Legitimate = {p_legit_benign_after*100:.2f}% | Phishing = {p_phish_benign_after*100:.2f}%")
    print(f"Delta:  {'+' if (p_legit_benign_after - p_legit_benign_before) > 0 else ''}{(p_legit_benign_after - p_legit_benign_before)*100:.2f}% shift")

if __name__ == "__main__":
    main()
