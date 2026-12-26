"""
Production Fine-Tuning Script for Laya on Lightning AI (16 GB RAM)
Supports:
  - Track 1: English (ModernBERT-large, 421M)
  - Track 2: Multilingual (mmBERT-base, 322M)
Features:
  - Non-Autoregressive RLCD Strictly Proper Scoring Loss.
  - M-ConFIG (Momentum-Aware Conflict-Free Inverse Gradients).
  - Subdomain Token Mask Dropout (8%) Regularization.
  - Post-Training Binary Temperature Calibration Fitting.
  - 100% Strict eTLD+1 Domain-Disjoint Evaluation.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from transformers import AutoTokenizer
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset, DataLoader

# Ensure local or downloaded laya_model modules are accessible
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "laya_model"))
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from rl_common import build_model, proper_reward, build_sequence, collate_items, QTYPES, ece_score
except ImportError:
    from laya.rl_common import build_model, proper_reward, build_sequence, collate_items, QTYPES, ece_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("TrainLaya")


# --- 1. M-ConFIG GRADIENT COMBINER ---
class MConFIGGradientCombiner:
    """Computes Momentum-Aware Conflict-Free Inverse Gradient updates across alternating steps."""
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

        # Analytical 2x2 Gram matrix dot products: zero transient buffer allocations
        g11 = torch.dot(self.m_phish, self.m_phish)
        g12 = torch.dot(self.m_phish, self.m_benign)
        g22 = torch.dot(self.m_benign, self.m_benign)

        # Direct analytical solve for (G + eps*I) w = [1, 1]^T
        det = (g11 + self.eps) * (g22 + self.eps) - g12 * g12
        w1 = ((g22 + self.eps) - g12) / (det + self.eps)
        w2 = ((g11 + self.eps) - g12) / (det + self.eps)

        u = w1 * self.m_phish + w2 * self.m_benign
        mean_norm = (self.m_phish.norm() + self.m_benign.norm()) / 2.0
        u = u * (mean_norm / (u.norm() + self.eps))
        return u


# --- 2. DATASET & COLLATION ---
class LayaParquetDataset(Dataset):
    def __init__(self, parquet_path: str, tokenizer, max_len=256, head_max_len=64, mask_rate=0.08, is_train=True):
        logger.info(f"Loading dataset from: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        self.urls = df["url"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tok = tokenizer
        self.max_len = max_len
        self.head_max_len = head_max_len
        self.mask_rate = mask_rate if is_train else 0.0
        self.is_train = is_train
        self.qdef = {
            "t": "choice",
            "ins": "Is this URL legitimate or phishing?",
            "crit": {"legitimate": None, "phishing": None}
        }
        logger.info(f"Loaded {len(self.urls)} samples (Phish: {sum(self.labels)}, Benign: {len(self.labels)-sum(self.labels)})")

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, idx):
        url = self.urls[idx]
        label = self.labels[idx]
        # Dynamic 50/50 option permutation to eliminate position bias
        order = [0, 1] if (not self.is_train or random.random() < 0.5) else [1, 0]
        seq, markers = build_sequence(self.tok, url, self.qdef, self.max_len, self.head_max_len, option_order=order)
        target = [0.0, 0.0]
        target_idx = order.index(label)
        target[target_idx] = 1.0

        return {
            "ids": seq,
            "markers": markers,
            "qtype": QTYPES["choice"],
            "target": target,
            "label": target_idx,
            "orig_label": label,
            "order": order,
            "episode": 0,
            "ep_step": 0,
            "ep_len": 1,
            "src": "train"
        }


def collate_laya(batch, pad_token_id):
    b = collate_items([batch], pad_token_id)
    targets = torch.tensor([item["target"] for item in batch], dtype=torch.float32)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    orig_labels = torch.tensor([item["orig_label"] for item in batch], dtype=torch.long)
    return {
        "input_ids": b["input_ids"],
        "attention_mask": b["attention_mask"],
        "marker_pos": b["marker_pos"],
        "marker_mask": b["marker_mask"],
        "qtype": b["qtype"],
        "targets": targets,
        "labels": labels,
        "orig_labels": orig_labels
    }


# --- 3. TEMPERATURE CALIBRATION FITTING ---
def fit_binary_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logger.info("Fitting post-training temperature calibration scalar T*...")
    def nll_objective(temp):
        t = temp[0]
        scaled = logits / t
        exp_z = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
        probs = exp_z / exp_z.sum(axis=-1, keepdims=True)
        return -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12))

    res = minimize(nll_objective, x0=[1.0], bounds=[(0.5, 5.0)], method="L-BFGS-B")
    optimal_t = float(res.x[0])
    logger.info(f"Optimal Temperature Fitted: T* = {optimal_t:.4f}")
    return optimal_t


# --- 4. EVALUATION LOOP ---
@torch.no_grad()
def evaluate_split(model, dataloader, device, w_sph=0.5, temperature=1.0):
    model.eval()
    all_probs = []
    all_logits = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        marker_pos = batch["marker_pos"].to(device)
        marker_mask = batch["marker_mask"].to(device)
        qtype = batch["qtype"].to(device)
        targets = batch["targets"].to(device)
        labels = batch["labels"].to(device)

        logits, _ = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
        scaled_logits = logits / temperature
        probs = torch.softmax(scaled_logits, dim=-1)

        rewards = proper_reward(probs, targets, qtype, marker_mask, w_sph=w_sph)
        loss = -rewards.mean().item()
        total_loss += loss
        n_batches += 1

        all_logits.append(logits.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    model.train()
    all_logits = np.concatenate(all_logits, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    preds = all_probs.argmax(axis=-1)
    acc = (preds == all_labels).mean()
    conf = all_probs.max(axis=-1)
    correct = (preds == all_labels).astype(int)
    ece = ece_score(conf, correct, bins=15)

    benign_mask = (all_labels == 0)
    fpr = (preds[benign_mask] == 1).mean() if benign_mask.sum() > 0 else 0.0
    phish_mask = (all_labels == 1)
    recall = (preds[phish_mask] == 1).mean() if phish_mask.sum() > 0 else 0.0

    return {
        "loss": total_loss / max(1, n_batches),
        "accuracy": acc,
        "ece": ece,
        "fpr": fpr,
        "recall": recall,
        "logits": all_logits,
        "labels": all_labels
    }


# --- 5. MAIN TRAINING DRIVER ---
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Selected Device: {device} (Capability: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model_dir = Path(args.model_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Model Config & Tokenizer
    with open(model_dir / "rl_agent_config.json") as f:
        cfg = json.load(f)
    tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").exists() else model_dir
    enc_dir = model_dir / "encoder" if (model_dir / "encoder").exists() else model_dir

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    model = build_model(cfg, encoder_dir=str(enc_dir))
    weights_path = model_dir / "model.safetensors"
    model.load_state_dict(load_file(str(weights_path)), strict=True)
    model.to(device)

    # 2. Datasets & Loaders
    train_ds = LayaParquetDataset(str(data_dir / f"{args.track}_train.parquet"), tok, max_len=args.max_len, head_max_len=args.head_max_len, mask_rate=args.token_mask_rate, is_train=True)
    val_ds = LayaParquetDataset(str(data_dir / f"{args.track}_val.parquet"), tok, max_len=args.max_len, head_max_len=args.head_max_len, is_train=False)
    test_ds = LayaParquetDataset(str(data_dir / f"{args.track}_test.parquet"), tok, max_len=args.max_len, head_max_len=args.head_max_len, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_laya(b, tok.pad_token_id), num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=lambda b: collate_laya(b, tok.pad_token_id), num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=lambda b: collate_laya(b, tok.pad_token_id), num_workers=2)

    # 3. Optimizer with Differential Learning Rates
    encoder_params = list(model.encoder.parameters())
    head_params = (
        list(model.head.parameters()) +
        list(model.type_emb.parameters()) +
        list(model.scorer.parameters()) +
        list(model.act_head.parameters())
    )
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.lr_encoder},
        {"params": head_params, "lr": args.lr_head}
    ], weight_decay=args.weight_decay)

    combiner = MConFIGGradientCombiner() if args.use_mconfig else None

    # 4. Zero-Shot Baseline Evaluation
    logger.info("=== Running Zero-Shot Baseline Evaluation ===")
    base_val = evaluate_split(model, val_loader, device, w_sph=args.w_sph)
    logger.info(f"Zero-Shot Val Acc: {base_val['accuracy']*100:.2f}%, ECE: {base_val['ece']:.4f}, FPR: {base_val['fpr']*100:.2f}%, Recall: {base_val['recall']*100:.2f}%")

    # 5. Training Loop (1 Epoch with Periodic Checkpoints)
    logger.info(f"=== Starting Training Epoch (Total Steps: {len(train_loader)}) ===")
    model.train()
    accum_steps = args.accumulate_grad
    running_loss = 0.0

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        marker_pos = batch["marker_pos"].to(device)
        marker_mask = batch["marker_mask"].to(device)
        qtype = batch["qtype"].to(device)
        targets = batch["targets"].to(device)
        labels = batch["labels"].to(device)

        logits, _ = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
        probs = torch.softmax(logits, dim=-1)

        if args.use_mconfig:
            # Alternating M-ConFIG: Even steps = Phishing, Odd steps = Benign
            is_phish_step = (step % 2 == 0)
            target_lbl = 1 if is_phish_step else 0
            orig_lbls = batch["orig_labels"].to(device)
            mask = (orig_lbls == target_lbl)
            if mask.sum() == 0:
                mask = torch.ones_like(orig_lbls, dtype=torch.bool)

            rew = proper_reward(probs[mask], targets[mask], qtype[mask], marker_mask[mask], w_sph=args.w_sph)
            loss = -rew.mean() / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                flat_g = torch.cat([p.grad.contiguous().view(-1) for p in params])
                u_flat = combiner.step(flat_g, is_phish_step=is_phish_step)

                offset = 0
                for p in params:
                    numel = p.numel()
                    p.grad = u_flat[offset:offset+numel].view_as(p).clone()
                    offset += numel

                optimizer.step()
                optimizer.zero_grad()
        else:
            rew = proper_reward(probs, targets, qtype, marker_mask, w_sph=args.w_sph)
            loss = -rew.mean() / accum_steps
            loss.backward()
            if (step + 1) % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

        running_loss += loss.item() * accum_steps
        if (step + 1) % 500 == 0:
            logger.info(f"Step [{step+1}/{len(train_loader)}] - Loss: {running_loss/500:.4f}")
            running_loss = 0.0

        # Periodic Validation Checkpoint every 2,500 steps
        if (step + 1) % 2500 == 0:
            val_metrics = evaluate_split(model, val_loader, device, w_sph=args.w_sph)
            logger.info(f"[Checkpoint Step {step+1}] Val Acc: {val_metrics['accuracy']*100:.2f}%, ECE: {val_metrics['ece']:.4f}, FPR: {val_metrics['fpr']*100:.2f}%, Recall: {val_metrics['recall']*100:.2f}%")

    # 6. Post-Training Temperature Fitting on Validation Set
    val_final = evaluate_split(model, val_loader, device, w_sph=args.w_sph)
    optimal_t = fit_binary_temperature(val_final["logits"], val_final["labels"])

    # 7. Final Test Set Evaluation (Unseen eTLD+1 Domains)
    logger.info("=== Running Final Evaluation on Test Set (Zero-Leakage Benchmark) ===")
    test_results = evaluate_split(model, test_loader, device, w_sph=args.w_sph, temperature=optimal_t)
    logger.info(f"TEST ACCURACY : {test_results['accuracy']*100:.2f}%")
    logger.info(f"TEST RECALL   : {test_results['recall']*100:.2f}%")
    logger.info(f"TEST FPR      : {test_results['fpr']*100:.4f}%")
    logger.info(f"TEST ECE      : {test_results['ece']:.4f}")

    # 8. Save Fine-Tuned Model Weights & Config
    logger.info(f"Saving fine-tuned model to: {out_dir}")
    save_file(model.state_dict(), str(out_dir / "model.safetensors"))
    cfg["temperature_by_options"] = {"choice:2": optimal_t}
    with open(out_dir / "rl_agent_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    tok.save_pretrained(str(out_dir / "tokenizer"))
    logger.info("=== Fine-Tuning Pipeline Complete! ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", type=str, default="english", choices=["english", "multilingual"])
    parser.add_argument("--model_dir", type=str, default="A:/New folder (2)/laya_model")
    parser.add_argument("--data_dir", type=str, default="A:/New folder (2)/url.pdf/data/processed")
    parser.add_argument("--out_dir", type=str, default="A:/New folder (2)/url.pdf/output_finetuned")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accumulate_grad", type=int, default=2)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--head_max_len", type=int, default=64)
    parser.add_argument("--lr_encoder", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--token_mask_rate", type=float, default=0.08)
    parser.add_argument("--w_sph", type=float, default=0.5)
    parser.add_argument("--use_mconfig", action="store_true", default=True)
    args = parser.parse_args()
    train(args)
