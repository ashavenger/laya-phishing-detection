"""
Option Randomization Experiment:
1. Eliminates option position bias by randomizing option order per URL ([0, 1] vs [1, 0]).
2. Trains from fresh baseline weights (model.safetensors).
3. Uses 64 balanced samples (32 phishing, 32 benign) from english_train.parquet across 20 epochs.
4. Measures training convergence and position-invariant generalization on unseen test URLs.
"""

import sys
from pathlib import Path
import json
import time
import random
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


def evaluate_url_both_orders(model, tok, url: str):
    """Evaluates a URL under both option permutations ([legit, phish] and [phish, legit]) to measure position bias."""
    qdef = {"t": "choice", "ins": "Is this URL legitimate or phishing?", "crit": {"legitimate": None, "phishing": None}}
    
    # Order A: [0, 1] -> Marker 0 is legit, Marker 1 is phish
    seq_a, markers_a = build_sequence(tok, url, qdef, 256, 64, option_order=[0, 1])
    item_a = {"ids": seq_a, "markers": markers_a, "qtype": QTYPES["choice"], "target": [0.5, 0.5], "label": 0, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "eval"}
    b_a = collate_items([[item_a]], tok.pad_token_id)
    
    # Order B: [1, 0] -> Marker 0 is phish, Marker 1 is legit
    seq_b, markers_b = build_sequence(tok, url, qdef, 256, 64, option_order=[1, 0])
    item_b = {"ids": seq_b, "markers": markers_b, "qtype": QTYPES["choice"], "target": [0.5, 0.5], "label": 0, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "eval"}
    b_b = collate_items([[item_b]], tok.pad_token_id)

    with torch.no_grad():
        logits_a, _ = model(b_a["input_ids"], b_a["attention_mask"], b_a["marker_pos"], b_a["marker_mask"], b_a["qtype"], detach_encoder=True)
        probs_a = torch.softmax(logits_a, dim=-1)[0]
        # in Order A: probs_a[0] is legit, probs_a[1] is phish
        p_phish_a = probs_a[1].item()

        logits_b, _ = model(b_b["input_ids"], b_b["attention_mask"], b_b["marker_pos"], b_b["marker_mask"], b_b["qtype"], detach_encoder=True)
        probs_b = torch.softmax(logits_b, dim=-1)[0]
        # in Order B: probs_b[0] is phish, probs_b[1] is legit
        p_phish_b = probs_b[0].item()

    # Position-invariant symmetric score
    p_phish_symmetric = (p_phish_a + p_phish_b) / 2.0
    position_gap = abs(p_phish_a - p_phish_b)
    return p_phish_a, p_phish_b, p_phish_symmetric, position_gap


def run_experiment():
    print("=== STARTING OPTION RANDOMIZATION EXPERIMENT ===")
    t_start = time.time()
    random.seed(42)
    torch.manual_seed(42)

    model_dir = "A:/New folder (2)/laya_model"
    data_path = "A:/New folder (2)/url.pdf/data/processed/english_train.parquet"
    test_path = "A:/New folder (2)/url.pdf/data/processed/english_test.parquet"

    # 1. Sample 64 URLs (32 Phishing, 32 Benign)
    df = pd.read_parquet(data_path)
    phish_df = df[df["label"] == 1].head(32)
    benign_df = df[df["label"] == 0].head(32)
    batch_df = pd.concat([phish_df, benign_df]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Dataset Loaded: 64 URLs (32 Phishing, 32 Benign)")

    tok = AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer")
    qdef = {"t": "choice", "ins": "Is this URL legitimate or phishing?", "crit": {"legitimate": None, "phishing": None}}

    # 2. Load FRESH BASELINE MODEL
    print("Loading fresh baseline checkpoint from model.safetensors...")
    with open(f"{model_dir}/rl_agent_config.json") as f:
        cfg = json.load(f)
    model = build_model(cfg, encoder_dir=f"{model_dir}/encoder")
    model.load_state_dict(load_file(f"{model_dir}/model.safetensors"), strict=True)
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = False

    initial_scorer_w = model.scorer[1].weight.clone().detach()

    # 3. Test Samples for Unseen Evaluation
    test_df = pd.read_parquet(test_path)
    test_phish = test_df[test_df["label"] == 1].sample(1, random_state=777).iloc[0]["url"]
    test_benign = test_df[test_df["label"] == 0].sample(1, random_state=888).iloc[0]["url"]

    # Baseline Zero-Shot Evaluation under both permutations
    pa_p, pb_p, psym_p, gap_p = evaluate_url_both_orders(model, tok, test_phish)
    pa_b, pb_b, psym_b, gap_b = evaluate_url_both_orders(model, tok, test_benign)

    print("\n--- ZERO-SHOT BASELINE POSITION BIAS CHECK ---")
    print(f"Test Phish URL: {test_phish}")
    print(f"  Order [legit, phish]: P(Phish) = {pa_p*100:.2f}%")
    print(f"  Order [phish, legit]: P(Phish) = {pb_p*100:.2f}%")
    print(f"  Position Gap: {gap_p*100:.2f}% | Symmetric P(Phish): {psym_p*100:.2f}%\n")
    print(f"Test Benign URL: {test_benign}")
    print(f"  Order [legit, phish]: P(Phish) = {pa_b*100:.2f}%")
    print(f"  Order [phish, legit]: P(Phish) = {pb_b*100:.2f}%")
    print(f"  Position Gap: {gap_b*100:.2f}% | Symmetric P(Phish): {psym_b*100:.2f}%\n")

    # 4. TRAINING WITH DYNAMIC OPTION RANDOMIZATION (20 EPOCHS)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    combiner = MConFIGGradientCombiner()

    micro_batch_size = 16
    print("--- Training 20 Epochs with Random Option Order Per Sample ---")

    for epoch in range(1, 21):
        t_epoch_start = time.time()
        
        # Build items with freshly randomized option orders for every single sample
        raw_items = []
        for _, row in batch_df.iterrows():
            order = random.choice([[0, 1], [1, 0]])  # 50% chance order [0, 1], 50% chance order [1, 0]
            seq, markers = build_sequence(tok, row["url"], qdef, 256, 64, option_order=order)
            true_label = int(row["label"])
            # Target probability 1.0 at marker corresponding to true class
            target_idx = order.index(true_label)
            t = [0.0, 0.0]
            t[target_idx] = 1.0
            raw_items.append({
                "ids": seq, "markers": markers, "qtype": QTYPES["choice"],
                "target": t, "label": target_idx, "orig_label": true_label,
                "order": order, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "train"
            })

        # Process in micro-batches
        epoch_loss = 0.0
        epoch_correct = 0
        total_samples = len(raw_items)

        for mb_idx in range(0, total_samples, micro_batch_size):
            mb_items = raw_items[mb_idx : mb_idx + micro_batch_size]
            b = collate_items([mb_items], tok.pad_token_id)
            targets = torch.tensor([x["target"] for x in mb_items], dtype=torch.float32)
            targets_idx = torch.tensor([x["label"] for x in mb_items], dtype=torch.long)

            optimizer.zero_grad()
            logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"], detach_encoder=True)
            probs = torch.softmax(logits, dim=-1)
            rewards = proper_reward(probs, targets, b["qtype"], b["marker_mask"], w_sph=0.5)
            loss = -rewards.mean()

            preds = probs.argmax(dim=-1)
            epoch_correct += (preds == targets_idx).sum().item()
            epoch_loss += loss.item() * len(mb_items)

            loss.backward()
            params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            flat_g = torch.cat([p.grad.contiguous().view(-1) for p in params])
            is_phish_step = ((epoch + mb_idx // micro_batch_size) % 2 != 0)
            u_flat = combiner.step(flat_g, is_phish_step=is_phish_step)

            offset = 0
            for p in params:
                numel = p.numel()
                p.grad = u_flat[offset:offset+numel].view_as(p).clone()
                offset += numel

            optimizer.step()

        epoch_loss /= total_samples
        epoch_acc = (epoch_correct / total_samples) * 100.0
        current_scorer_w = model.scorer[1].weight.detach()
        w_delta = torch.norm(current_scorer_w - initial_scorer_w).item()
        epoch_dur = time.time() - t_epoch_start

        if epoch in [1, 2, 5, 10, 15, 20]:
            print(f"Epoch {epoch:02d}/20 | Loss: {epoch_loss:.4f} | Batch Acc: {epoch_acc:5.1f}% | ||Delta_W||: {w_delta:.4f} | ({epoch_dur:.2f}s)")

    total_time = time.time() - t_start
    print(f"\n=== TRAINING COMPLETE ({total_time:.1f}s total) ===")
    print(f"Final 64-Batch Accuracy: {epoch_acc:.1f}%")
    print(f"Final Weight Delta ||Delta_W||: {w_delta:.4f}")

    # 5. POST-TRAINING EVALUATION UNDER BOTH PERMUTATIONS
    pa_p_after, pb_p_after, psym_p_after, gap_p_after = evaluate_url_both_orders(model, tok, test_phish)
    pa_b_after, pb_b_after, psym_b_after, gap_b_after = evaluate_url_both_orders(model, tok, test_benign)

    print("\n=== POST-TRAINING EVALUATION (WITH OPTION RANDOMIZATION) ===")
    print(f"--- [TEST PHISHING URL] ---")
    print(f"URL: {test_phish}")
    print(f"  Order [legit, phish]: P(Phish) = {pa_p_after*100:.2f}%")
    print(f"  Order [phish, legit]: P(Phish) = {pb_p_after*100:.2f}%")
    print(f"  Position Gap: {gap_p_after*100:.2f}% (was {gap_p*100:.2f}%)")
    print(f"  Symmetric P(Phish): {psym_p_after*100:.2f}%\n")

    print(f"--- [TEST BENIGN URL] ---")
    print(f"URL: {test_benign}")
    print(f"  Order [legit, phish]: P(Phish) = {pa_b_after*100:.2f}%")
    print(f"  Order [phish, legit]: P(Phish) = {pb_b_after*100:.2f}%")
    print(f"  Position Gap: {gap_b_after*100:.2f}% (was {gap_b*100:.2f}%)")
    print(f"  Symmetric P(Phish): {psym_b_after*100:.2f}%\n")


if __name__ == "__main__":
    run_experiment()
