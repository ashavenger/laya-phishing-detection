import sys
from pathlib import Path
import json
import time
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

def run_25_epochs():
    print("=== STARTING 25-EPOCH CONTINUATION TRAINING ===")
    t_start = time.time()
    model_dir = "A:/New folder (2)/laya_model"
    data_path = "A:/New folder (2)/url.pdf/data/processed/english_train.parquet"
    test_path = "A:/New folder (2)/url.pdf/data/processed/english_test.parquet"

    df = pd.read_parquet(data_path)
    phish_df = df[df["label"] == 1].head(4)
    benign_df = df[df["label"] == 0].head(4)
    batch_df = pd.concat([phish_df, benign_df]).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer")
    qdef = {"t": "choice", "ins": "Is this URL legitimate or phishing?", "crit": {"legitimate": None, "phishing": None}}

    raw_items = []
    for _, row in batch_df.iterrows():
        seq, markers = build_sequence(tok, row["url"], qdef, 256, 64)
        t = [0.0, 0.0]
        t[int(row["label"])] = 1.0
        raw_items.append({"ids": seq, "markers": markers, "qtype": QTYPES["choice"], "target": t, "label": int(row["label"]), "episode": 0, "ep_step": 0, "ep_len": 1, "src": "train"})

    b = collate_items([raw_items], tok.pad_token_id)
    targets = torch.tensor([x["target"] for x in raw_items], dtype=torch.float32)
    labels = torch.tensor([x["label"] for x in raw_items], dtype=torch.long)

    with open(f"{model_dir}/rl_agent_config.json") as f:
        cfg = json.load(f)
    model = build_model(cfg, encoder_dir=f"{model_dir}/encoder")
    model.load_state_dict(load_file(f"{model_dir}/model.safetensors"), strict=True)
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = False

    initial_scorer_w = model.scorer[1].weight.clone().detach()

    # Two random test samples for transfer monitoring
    test_df = pd.read_parquet(test_path)
    rand_phish = test_df[test_df["label"] == 1].sample(1, random_state=123).iloc[0]["url"]
    rand_benign = test_df[test_df["label"] == 0].sample(1, random_state=456).iloc[0]["url"]

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    combiner = MConFIGGradientCombiner()

    print(f"Batch loaded (8 samples). Initializing 25 epochs...\n")

    for epoch in range(1, 26):
        t_epoch_start = time.time()
        optimizer.zero_grad()
        logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"], detach_encoder=True)
        probs = torch.softmax(logits, dim=-1)
        rewards = proper_reward(probs, targets, b["qtype"], b["marker_mask"], w_sph=0.5)
        loss = -rewards.mean()

        preds = probs.argmax(dim=-1)
        acc = (preds == labels).float().mean() * 100.0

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
        current_scorer_w = model.scorer[1].weight.detach()
        w_delta = torch.norm(current_scorer_w - initial_scorer_w).item()
        epoch_dur = time.time() - t_epoch_start

        # Log every epoch
        print(f"Epoch {epoch:02d}/25 | Loss: {loss.item():.4f} | Batch Acc: {acc.item():.1f}% | ||Delta_W||: {w_delta:.4f} | ({epoch_dur:.2f}s)")

    total_time = time.time() - t_start
    print(f"\n=== TRAINING COMPLETE ({total_time:.1f}s total) ===")
    print(f"Final Batch Loss     : {loss.item():.4f}")
    print(f"Final Batch Accuracy : {acc.item():.1f}%")
    print(f"Total Weight Delta   : {w_delta:.4f}")

    # Evaluate random samples post 25-epochs
    p_legit_p, p_phish_p = evaluate_url(model, tok, rand_phish)
    p_legit_b, p_phish_b = evaluate_url(model, tok, rand_benign)

    print("\n--- GENERALIZATION TEST ON RANDOM TEST SAMPLES ---")
    print(f"[RANDOM PHISH]  {rand_phish}")
    print(f"  -> Phishing Prob: {p_phish_p*100:.2f}% | Legit Prob: {p_legit_p*100:.2f}%")
    print(f"[RANDOM BENIGN] {rand_benign}")
    print(f"  -> Phishing Prob: {p_phish_b*100:.2f}% | Legit Prob: {p_legit_b*100:.2f}%")

if __name__ == "__main__":
    run_25_epochs()
