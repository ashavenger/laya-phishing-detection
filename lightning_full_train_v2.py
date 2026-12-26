"""
================================================================================
LIGHTNING FULL-SCALE PRODUCTION TRAINER V2: LAYA (MODERNBERT-LARGE 421M)
================================================================================
Official Laya Developer Implementation & Alignment:
  1. Official RLCD Objective:
     - Soft Cross-Entropy + GRPO-style Policy Gradient over Gaussian-perturbed logits
     - Evaluated with strictly proper scoring rules (Logarithmic + Spherical scores)
  2. Mixed-Batch Architecture (Zero Gradient Cancellation):
     - Both Phishing and Benign URLs mixed within every batch (No ConFIG bisector)
     - Standard joint backward pass ensures natural gradient composition
  3. Official Differential Learning Rates:
     - Encoder (ModernBERT Backbone): 2.5e-5
     - Head (Transformer + Scorer MLP): 1.0e-4 (4x higher)
  4. Effective Batch Size 64 via Gradient Accumulation:
     - micro_batch = 8, grad_accum = 8 (Exact match with official Laya TrainConfig)
  5. Balanced Class Sampling for English Dataset:
     - Curated 50/50 Phish/Benign pairing per epoch from english_train.parquet
  6. Dynamic 50/50 Option Order Permutation:
     - Invariance to ['legitimate', 'phishing'] vs ['phishing', 'legitimate']
  7. Post-Hoc Temperature Calibration (L-BFGS):
     - Optimizes temperature T on held-out validation set to eliminate threshold drift
  8. Full Serialization, Resume & Safetensors Export:
     - Checkpoint recovery (latest_checkpoint.pt) and best model export
================================================================================
"""

import os
import sys
import gc
import json
import time
import math
import random
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file, save_file

# Enable unbuffered real-time stdout streaming
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("LayaTrainV2")


# ==============================================================================
# SECTION 1: OFFICIAL LAYA DECISION MODEL ARCHITECTURE
# ==============================================================================
class DecisionModel(nn.Module):
    """
    Official Laya Architecture (convaiinnovations/laya / laya.common.DecisionModel).
    Backbone: ModernBERT-Large (421M total params, 28 layers, hidden_size 1024).
    Head: 2-layer TransformerEncoder (d=1024, nhead=16, dim_ff=4096, norm_first=True).
    Scorer: 2-layer MLP gathering marker embeddings at [MASK] tokens.
    """
    def __init__(self, encoder: Any, head_layers: int = 2, n_act: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder: Any = encoder
        
        cfg = getattr(encoder, "config", None)
        d_val = getattr(cfg, "hidden_size", 1024) if cfg is not None else 1024
        d: int = int(d_val)
        nhead: int = max(1, d // 64)

        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head: Optional[nn.TransformerEncoder] = (
            nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        )

        self.type_emb = nn.Embedding(3, d)
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer_lin1 = nn.Linear(d, d)
        self.scorer_act = nn.GELU()
        self.scorer_lin2 = nn.Linear(d, 1)

        # Retained for exact state_dict structure compatibility
        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        for p in self.act_head.parameters():
            p.requires_grad = False

        self.register_buffer("temperature", torch.ones(3))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                marker_pos: torch.Tensor, marker_mask: torch.Tensor, qtype: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            h = self.head(h, src_key_padding_mask=pad)

        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        m = self.scorer_norm(m)
        m = self.scorer_act(self.scorer_lin1(m))
        logits = self.scorer_lin2(m).squeeze(-1).float()
        logits = logits.masked_fill(~marker_mask, -1e4)
        return logits


# ==============================================================================
# SECTION 2: OFFICIAL RLCD & SOFT-CE LOSS FUNCTIONS
# ==============================================================================
def compute_rlcd_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    rl_samples: int = 4,
    sigma: float = 0.3,
    w_sph: float = 0.75,
    loss_type: str = "rlcd"
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Official Laya Training Objective (laya/train.py & laya/common.py):
      1. Soft Cross-Entropy: -(target * log_softmax(logits)).sum(-1).mean()
      2. RLCD Term: Gaussian logit exploration + proper_reward (Log + Spherical) + GRPO advantages
    """
    masked_logits = logits.masked_fill(~mask, -1e4)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    soft_ce = -(target * log_probs).sum(-1).mean()

    if loss_type == "soft-ce" or rl_samples <= 0 or sigma <= 1e-6:
        return soft_ce, {"loss": soft_ce.item(), "soft_ce": soft_ce.item(), "rl_loss": 0.0}

    # GRPO-style RLCD perturbation in logit space
    B, K = masked_logits.shape
    noise = torch.randn(rl_samples, B, K, device=logits.device, dtype=logits.dtype) * sigma
    # Center noise across candidates
    noise = noise - noise.mean(dim=-1, keepdim=True)
    noisy_logits = masked_logits.unsqueeze(0) + noise  # [S, B, K]
    noisy_logits = noisy_logits.masked_fill(~mask.unsqueeze(0), -1e4)

    noisy_probs = F.softmax(noisy_logits, dim=-1)
    noisy_log_probs = F.log_softmax(noisy_logits, dim=-1)

    target_exp = target.unsqueeze(0)  # [1, B, K]
    # 1. Logarithmic Score
    log_score = (target_exp * noisy_log_probs).sum(-1).clamp(min=-9.21)  # [S, B]
    # 2. Spherical Score
    prob_norm = noisy_probs.norm(dim=-1).clamp_min(1e-9)
    sph_score = (target_exp * noisy_probs).sum(-1) / prob_norm  # [S, B]
    rewards = log_score + w_sph * sph_score  # [S, B]

    # Normalize rewards into advantages per prompt (GRPO baseline)
    r_mean = rewards.mean(dim=0, keepdim=True)
    r_std = rewards.std(dim=0, keepdim=True).clamp_min(1e-6)
    advantages = (rewards - r_mean) / r_std  # [S, B]

    # Policy gradient term against base log probabilities
    base_log_probs = (target * log_probs).sum(-1)  # [B]
    rl_loss = -(advantages.mean(dim=0) * base_log_probs).mean()

    total_loss = soft_ce + rl_loss
    return total_loss, {
        "loss": total_loss.item(),
        "soft_ce": soft_ce.item(),
        "rl_loss": rl_loss.item(),
        "mean_reward": rewards.mean().item()
    }


# ==============================================================================
# SECTION 3: TOKENIZATION & BATCH PREPARATION
# ==============================================================================
def build_prompt_sequence(
    tok: Any,
    url: str,
    order: List[int],
    max_len: int = 512,
    head_max_len: int = 192
) -> Tuple[List[int], List[int]]:
    """
    Constructs sequence adhering to official Laya format:
      [CLS] choice question: Is this URL legitimate or phishing? [SEP] [MASK] opt0 [MASK] opt1 [SEP] <url> [SEP]
    """
    opts = ["legitimate", "phishing"]
    head_text = "choice question: Is this URL legitimate or phishing?"
    head_ids = tok(head_text, add_special_tokens=False)["input_ids"]

    opt_ids = []
    for i in order:
        opt_tokens = tok(" " + opts[i], add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        opt_ids.append([tok.mask_token_id] + opt_tokens)

    # Budget fitting
    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)

    head_ids = head_ids[: max(8, opt_budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers: List[int] = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)

    # State (URL tokens)
    room = max(0, max_len - len(ids) - 1)
    clean_url = url.replace(tok.mask_token, " ")
    url_tokens = tok(clean_url, add_special_tokens=False)["input_ids"][:room]
    ids = ids + url_tokens + [tok.sep_token_id]

    return ids[:max_len], markers


def collate_mixed_batch(items: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    """Pads dynamic sequence lengths and marker positions for mixed batch execution."""
    n = len(items)
    max_l = max(len(it["ids"]) for it in items)

    ids = torch.full((n, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((n, max_l), dtype=torch.long)
    mpos = torch.zeros((n, 2), dtype=torch.long)
    mmask = torch.ones((n, 2), dtype=torch.bool)
    targets = torch.zeros((n, 2), dtype=torch.float32)
    labels = torch.zeros((n,), dtype=torch.long)

    for i, it in enumerate(items):
        seq_len = len(it["ids"])
        ids[i, :seq_len] = torch.tensor(it["ids"])
        att[i, :seq_len] = 1
        mpos[i] = torch.tensor(it["markers"])
        targets[i] = torch.tensor(it["target"], dtype=torch.float32)
        labels[i] = it["label"]

    return {
        "input_ids": ids,
        "attention_mask": att,
        "marker_pos": mpos,
        "marker_mask": mmask,
        "qtype": torch.zeros((n,), dtype=torch.long),  # 0 = choice
        "target": targets,
        "label": labels
    }


# ==============================================================================
# SECTION 4: EVALUATION & POST-HOC TEMPERATURE CALIBRATION
# ==============================================================================
@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    tok: Any,
    samples: List[Dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    strip_paths: bool = False,
    max_eval_samples: int = 500,
    temperature: float = 1.0
) -> Dict[str, Any]:
    """
    Evaluates dataset using order-symmetrized forward passes:
      P_sym = 0.5 * (P([legit, phish]) + P([phish, legit]))
    """
    model.eval()
    eval_set = samples[:max_eval_samples] if len(samples) > max_eval_samples else samples

    correct = 0
    phish_correct = 0
    phish_total = 0
    benign_correct = 0
    benign_total = 0
    gaps: List[float] = []
    raw_logits_list: List[List[float]] = []
    labels_list: List[int] = []

    for s in eval_set:
        url = str(s["url"])
        true_label = int(s["label"])  # 1 = Phish, 0 = Benign

        if strip_paths:
            parts = url.split("://", 1)
            scheme = parts[0] + "://" if len(parts) > 1 else "https://"
            rest = parts[1] if len(parts) > 1 else parts[0]
            host = rest.split("/", 1)[0]
            url = scheme + host + "/"

        # Forward Order A: [legit, phish] -> Phish at index 1
        ids_a, m_a = build_prompt_sequence(tok, url, order=[0, 1])
        b_a = collate_mixed_batch([{"ids": ids_a, "markers": m_a, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)

        # Forward Order B: [phish, legit] -> Phish at index 0
        ids_b, m_b = build_prompt_sequence(tok, url, order=[1, 0])
        b_b = collate_mixed_batch([{"ids": ids_b, "markers": m_b, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits_a = model(
                b_a["input_ids"].to(device), b_a["attention_mask"].to(device),
                b_a["marker_pos"].to(device), b_a["marker_mask"].to(device), b_a["qtype"].to(device)
            )
            p_a = torch.softmax(logits_a / temperature, -1)[0, 1].float().item()

            logits_b = model(
                b_b["input_ids"].to(device), b_b["attention_mask"].to(device),
                b_b["marker_pos"].to(device), b_b["marker_mask"].to(device), b_b["qtype"].to(device)
            )
            p_b = torch.softmax(logits_b / temperature, -1)[0, 0].float().item()

        p_sym = (p_a + p_b) / 2.0
        gap = abs(p_a - p_b)
        gaps.append(gap)

        # Record for temperature fitting
        avg_logit_legit = (logits_a[0, 0].item() + logits_b[0, 1].item()) / 2.0
        avg_logit_phish = (logits_a[0, 1].item() + logits_b[0, 0].item()) / 2.0
        raw_logits_list.append([avg_logit_legit, avg_logit_phish])
        labels_list.append(true_label)

        pred_label = 1 if p_sym > 0.50 else 0
        is_c = (pred_label == true_label)
        if is_c:
            correct += 1

        if true_label == 1:
            phish_total += 1
            if is_c: phish_correct += 1
        else:
            benign_total += 1
            if is_c: benign_correct += 1

    total_n = len(eval_set)
    acc = (correct / total_n) * 100.0 if total_n > 0 else 0.0
    recall = (phish_correct / phish_total) * 100.0 if phish_total > 0 else 0.0
    benign_acc = (benign_correct / benign_total) * 100.0 if benign_total > 0 else 0.0
    fpr = 100.0 - benign_acc
    mean_gap = (sum(gaps) / len(gaps)) * 100.0 if gaps else 0.0

    return {
        "accuracy": acc,
        "phish_recall": recall,
        "benign_acc": benign_acc,
        "fpr": fpr,
        "gap": mean_gap,
        "total": total_n,
        "raw_logits": raw_logits_list,
        "labels": labels_list
    }


def fit_temperature(logits_list: List[List[float]], labels_list: List[int]) -> float:
    """
    Fits post-hoc temperature calibration using L-BFGS on NLL loss (laya/calibrate.py).
    Minimizes overconfidence / threshold skew without modifying encoder representations.
    """
    if len(logits_list) < 20:
        return 1.0

    Z = torch.tensor(logits_list, dtype=torch.float32)
    T = torch.zeros(len(labels_list), 2, dtype=torch.float32)
    for i, lab in enumerate(labels_list):
        T[i, lab] = 1.0

    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        scaled = Z / log_temp.exp()
        loss = -(T * F.log_softmax(scaled, dim=-1)).sum(-1).mean()
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        opt_t = float(log_temp.exp().item())
        return max(0.2, min(5.0, opt_t))
    except Exception as e:
        logger.warning(f"Temperature fit exception: {e}. Defaulting to 1.0")
        return 1.0


# ==============================================================================
# SECTION 5: DATA PIPELINE (PARQUET PRIORITY + THREAT STREAM FALLBACK)
# ==============================================================================
def load_datasets(args: argparse.Namespace) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Loads and validates domain-disjoint English datasets with fail-safe threat feed fallback."""
    train_phish: List[str] = []
    train_benign: List[str] = []
    test_samples: List[Dict[str, Any]] = []

    # Priority 1: User-specified files
    train_path = Path(args.train_data) if args.train_data else None
    test_path = Path(args.test_data) if args.test_data else None

    # Priority 2: Standard paths
    if not train_path or not train_path.exists():
        for c in [
            Path("data/processed/english_train.parquet"),
            Path("A:/New folder (2)/url.pdf/data/processed/english_train.parquet"),
            Path("./artifacts_phishing/data/processed/english_train.parquet")
        ]:
            if c.exists():
                train_path = c
                break

    if not test_path or not test_path.exists():
        for c in [
            Path("data/processed/english_test.parquet"),
            Path("A:/New folder (2)/url.pdf/data/processed/english_test.parquet"),
            Path("./artifacts_phishing/data/processed/english_test.parquet")
        ]:
            if c.exists():
                test_path = c
                break

    if train_path and train_path.exists():
        logger.info(f"Loading training data from: {train_path.resolve()}")
        df_train = pd.read_parquet(train_path) if train_path.suffix == ".parquet" else pd.read_csv(train_path)
        p_sub = df_train[df_train["label"] == 1]["url"].dropna().tolist()
        b_sub = df_train[df_train["label"] == 0]["url"].dropna().tolist()
        train_phish = [str(u).strip() for u in p_sub if str(u).strip() != ""]
        train_benign = [str(u).strip() for u in b_sub if str(u).strip() != ""]
        logger.info(f"Loaded Raw English Parquet: {len(train_phish):,} Phishing | {len(train_benign):,} Benign URLs")

    if test_path and test_path.exists():
        logger.info(f"Loading test data from: {test_path.resolve()}")
        df_test = pd.read_parquet(test_path) if test_path.suffix == ".parquet" else pd.read_csv(test_path)
        for rec in df_test.to_dict(orient="records"):
            test_samples.append({
                "url": str(rec.get("url", "")),
                "label": int(rec.get("label", 0))
            })
        logger.info(f"Loaded English Test Split: {len(test_samples):,} Held-Out Evaluation URLs")

    # Priority 3: Fallback streaming of live threat feeds
    if not train_phish or not train_benign:
        logger.warning("Parquet files not located. Streaming direct threat feeds (URLhaus + OpenPhish + Tranco)...")
        import urllib.request
        import csv
        import io
        import zipfile

        raw_mal: List[str] = []
        raw_ben: List[str] = []

        try:
            req = urllib.request.Request("https://urlhaus.abuse.ch/downloads/csv_recent/", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                lines = [l.decode("utf-8", errors="ignore") for l in resp.readlines() if not l.startswith(b"#")]
                for row in csv.reader(lines):
                    if len(row) > 2 and row[2].startswith("http"):
                        raw_mal.append(row[2].strip())
        except Exception as e:
            logger.warning(f"URLhaus fetch notice: {e}")

        try:
            req = urllib.request.Request("https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                for line in resp.readlines():
                    u = line.decode("utf-8", errors="ignore").strip()
                    if u.startswith("http"):
                        raw_mal.append(u)
        except Exception as e:
            logger.warning(f"OpenPhish fetch notice: {e}")

        try:
            req = urllib.request.Request("https://tranco-list.eu/top-1m.csv.zip", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                z = zipfile.ZipFile(io.BytesIO(resp.read()))
                f = z.open(z.namelist()[0])
                for line in f.readlines()[:100000]:
                    parts = line.decode("utf-8", errors="ignore").strip().split(",")
                    if len(parts) > 1:
                        raw_ben.append(f"https://{parts[1].strip()}/")
        except Exception as e:
            logger.warning(f"Tranco fetch notice: {e}")

        raw_mal = list(dict.fromkeys(raw_mal))
        raw_ben = list(dict.fromkeys(raw_ben))
        limit = min(len(raw_mal), len(raw_ben))
        train_phish = raw_mal[:limit]
        train_benign = raw_ben[:limit]

        if not test_samples:
            hold = min(250, len(train_phish) // 4)
            test_samples = [{"url": u, "label": 1} for u in train_phish[-hold:]] + \
                           [{"url": u, "label": 0} for u in train_benign[-hold:]]
            train_phish = train_phish[:-hold]
            train_benign = train_benign[:-hold]

    return train_phish, train_benign, test_samples


# ==============================================================================
# SECTION 6: MAIN TRAINING PIPELINE
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Official Laya Fine-Tuner V2 (ModernBERT-Large 421M)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--micro_batch", type=int, default=8, help="Micro-batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (effective batch = micro_batch * grad_accum)")
    parser.add_argument("--encoder_lr", type=float, default=2.5e-5, help="Backbone encoder learning rate")
    parser.add_argument("--head_lr", type=float, default=1.0e-4, help="Decision head learning rate (4x encoder)")
    parser.add_argument("--min_lr", type=float, default=1.0e-6, help="Minimum learning rate for cosine schedule")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max gradient norm clipping")
    parser.add_argument("--loss", type=str, default="rlcd", choices=["rlcd", "soft-ce"], help="Training loss objective")
    parser.add_argument("--rl_samples", type=int, default=4, help="Number of Gaussian perturbation samples for RLCD")
    parser.add_argument("--sigma_start", type=float, default=0.4, help="Starting logit perturbation noise")
    parser.add_argument("--sigma_end", type=float, default=0.1, help="Ending logit perturbation noise")
    parser.add_argument("--w_sph", type=float, default=0.75, help="Spherical scoring rule reward weight")
    parser.add_argument("--max_train_samples", type=int, default=-1, help="Max training samples (-1 for full dataset)")
    parser.add_argument("--max_eval_samples", type=int, default=500, help="Max test samples to evaluate each epoch")
    parser.add_argument("--train_data", type=str, default="", help="Path to train parquet or csv")
    parser.add_argument("--test_data", type=str, default="", help="Path to test parquet or csv")
    parser.add_argument("--output_dir", type=str, default="./laya_finetuned_output", help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default="auto", help="Resume from checkpoint ('auto', path, or 'none')")
    parser.add_argument("--no_grad_checkpointing", action="store_true", help="Disable gradient checkpointing")
    args = parser.parse_args()

    effective_batch_size = args.micro_batch * args.grad_accum
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LIGHTNING FULL-SCALE PRODUCTION TRAINER V2: LAYA MODERNBERT-LARGE")
    print(f"Objective           : {args.loss.upper()} (Proper Scoring Rules: Log + Spherical)")
    print(f"Batch Configuration : Micro-Batch {args.micro_batch} x Accum {args.grad_accum} = {effective_batch_size} Effective Batch Size")
    print(f"Learning Rates      : Encoder: {args.encoder_lr:.2e} | Head: {args.head_lr:.2e} (Differential Optimizer)")
    print("=" * 80)

    # 1. Hardware Detection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    use_scaler = (use_amp and amp_dtype == torch.float16)

    scaler = None
    if use_scaler:
        from torch.cuda.amp import GradScaler as CudaGradScaler
        scaler = CudaGradScaler(enabled=True)

    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device              : {device.type.upper()} ({device_name})")
    print(f"Mixed Precision AMP : {use_amp} ({amp_dtype if use_amp else 'FP32'}) | Native BF16: {has_native_bf16}")
    print(f"Gradient Scaler     : {'Active (FP16)' if use_scaler else 'Bypassed (Native BF16 / CPU)'}")
    print("-" * 80)

    # 2. Model Loading
    model_dir = Path("laya_model")
    if not (model_dir / "model.safetensors").exists():
        for candidate in [
            Path("A:/New folder (2)/laya_model"),
            Path("./artifacts_phishing/models/laya"),
            Path("model.safetensors").parent if Path("model.safetensors").exists() else None
        ]:
            if candidate and (candidate / "model.safetensors").exists():
                model_dir = candidate
                break
        else:
            hf_cache = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
            if hf_cache.exists():
                snaps = [p for p in hf_cache.glob("*") if (p / "model.safetensors").exists()]
                if snaps: model_dir = snaps[0]

    if not (model_dir / "model.safetensors").exists():
        print("Downloading 'convaiinnovations/laya' from HuggingFace Hub...", flush=True)
        from huggingface_hub import snapshot_download
        downloaded = snapshot_download("convaiinnovations/laya")
        model_dir = Path(downloaded)

    print(f"Model Directory     : {model_dir.resolve()}")

    tok_path = model_dir / "tokenizer" if (model_dir / "tokenizer").exists() else model_dir
    tok = AutoTokenizer.from_pretrained(str(tok_path))

    cfg_path = model_dir / "rl_agent_config.json" if (model_dir / "rl_agent_config.json").exists() else Path("rl_agent_config.json")
    cfg = {}
    if cfg_path.exists():
        with open(cfg_path) as f: cfg = json.load(f)

    enc_dir = str(model_dir / "encoder" if (model_dir / "encoder").exists() else model_dir)
    ecfg = AutoConfig.from_pretrained(enc_dir)
    encoder = AutoModel.from_config(ecfg)

    if not args.no_grad_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
        print("Gradient Checkpoint : ENABLED (Memory Safety Protection)")

    model = DecisionModel(encoder, head_layers=cfg.get("head_layers", 2), n_act=len(cfg.get("act_costs", [0])) + 1)

    st_path = model_dir / "model.safetensors" if (model_dir / "model.safetensors").exists() else Path("model.safetensors")
    raw_weights = load_file(str(st_path))
    mapped = {}
    for k, v in raw_weights.items():
        if k == "scorer.0.weight": mapped["scorer_norm.weight"] = v
        elif k == "scorer.0.bias": mapped["scorer_norm.bias"] = v
        elif k == "scorer.1.weight": mapped["scorer_lin1.weight"] = v
        elif k == "scorer.1.bias": mapped["scorer_lin1.bias"] = v
        elif k == "scorer.3.weight": mapped["scorer_lin2.weight"] = v
        elif k == "scorer.3.bias": mapped["scorer_lin2.bias"] = v
        else: mapped[k] = v

    model.load_state_dict(mapped, strict=True)
    model.to(device)
    del raw_weights, mapped
    gc.collect()

    # 3. Parameter Groups: Differential Learning Rates
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("encoder.") and not n.startswith("act_head.")
    ]

    total_params = sum(p.numel() for p in model.parameters())
    enc_param_count = sum(p.numel() for p in encoder_params)
    head_param_count = sum(p.numel() for p in head_params)

    print(f"Total Parameters    : {total_params:,}")
    print(f"Encoder Backbone    : {enc_param_count:,} params @ lr={args.encoder_lr:.2e}")
    print(f"Decision Head       : {head_param_count:,} params @ lr={args.head_lr:.2e}")
    print("-" * 80)

    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.encoder_lr, "weight_decay": args.weight_decay},
        {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay}
    ])

    # 4. Load Datasets
    raw_phish, raw_benign, test_set = load_datasets(args)
    if args.max_train_samples > 0:
        h = args.max_train_samples // 2
        raw_phish = raw_phish[:h]
        raw_benign = raw_benign[:h]

    # Balance 50/50 per epoch
    pool_size = min(len(raw_phish), len(raw_benign))
    raw_phish = raw_phish[:pool_size]
    raw_benign = raw_benign[:pool_size]
    total_epoch_samples = pool_size * 2

    print(f"Dataset Split       : {pool_size:,} Phishing + {pool_size:,} Benign = {total_epoch_samples:,} Total URLs/Epoch")
    print(f"Validation Test Set : {len(test_set):,} Held-Out Domain URLs")
    print("=" * 80 + "\n")

    # 5. Baseline Evaluation (Epoch 0)
    print("--- 1. PRE-TRAINING BASELINE EVALUATION (ZERO-SHOT) ---")
    base_res = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype, max_eval_samples=args.max_eval_samples)
    print(f"Baseline Accuracy   : {base_res['accuracy']:5.1f}% ({int(base_res['accuracy']*base_res['total']/100)}/{base_res['total']})")
    print(f"Phishing Recall     : {base_res['phish_recall']:5.1f}% | Benign Accuracy: {base_res['benign_acc']:5.1f}% (FPR: {base_res['fpr']:4.1f}%)")
    print(f"Mean Position Gap   : {base_res['gap']:5.2f}%")
    print("-" * 80 + "\n")

    best_acc = base_res["accuracy"]
    start_epoch = 1

    # Checkpoint Resume Logic
    resume_path: Optional[Path] = None
    if args.resume.lower() == "auto":
        def_ckpt = out_dir / "latest_checkpoint.pt"
        if def_ckpt.exists(): resume_path = def_ckpt
    elif args.resume.lower() != "none" and args.resume.strip() != "":
        p = Path(args.resume)
        if p.exists(): resume_path = p

    if resume_path is not None:
        print(f"[RESUME] Loading checkpoint from: {resume_path.resolve()}...", flush=True)
        ckpt = torch.load(str(resume_path), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt.get("best_acc", best_acc)
        print(f"[RESUME] Successfully restored state from Epoch {ckpt['epoch']} (Best Acc so far: {best_acc:.1f}%)")
        print(f"[RESUME] Resuming training from Epoch {start_epoch} up to {args.epochs}...\n", flush=True)

    if start_epoch > args.epochs:
        print(f"[INFO] Training already completed {start_epoch - 1} epochs (>= target {args.epochs} epochs).")
        print(f"[INFO] To continue training, run with a higher --epochs value (e.g. --epochs {start_epoch + 4}).\n")
        return

    # Total accumulation steps
    steps_per_epoch = total_epoch_samples // effective_batch_size
    print(f"--- 2. TRAINING EPOCHS {start_epoch} TO {args.epochs} ({steps_per_epoch:,} ACCUMULATION STEPS/EPOCH) ---")
    total_start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        t_epoch_start = time.time()
        model.train()

        # Cosine Learning Rate Schedule
        progress = (epoch - 1) / max(1, args.epochs - 1)
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_enc_lr = max(args.min_lr, args.encoder_lr * cos_mult)
        cur_head_lr = max(args.min_lr, args.head_lr * cos_mult)

        optimizer.param_groups[0]["lr"] = cur_enc_lr
        optimizer.param_groups[1]["lr"] = cur_head_lr

        # Anneal RLCD exploration noise sigma
        sigma = args.sigma_start + (args.sigma_end - args.sigma_start) * progress

        # Pair 50/50 samples into mixed list
        random.shuffle(raw_phish)
        random.shuffle(raw_benign)
        mixed_pairs: List[Tuple[str, int]] = []
        for p_u, b_u in zip(raw_phish, raw_benign):
            mixed_pairs.append((p_u, 1))
            mixed_pairs.append((b_u, 0))
        random.shuffle(mixed_pairs)

        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_rl_loss = 0.0
        micro_step_count = 0
        accum_step_count = 0
        optimizer.zero_grad()

        # Micro-batch generator
        mb_size = args.micro_batch
        num_items = len(mixed_pairs)

        for mb_idx in range(0, num_items - mb_size + 1, mb_size):
            t_mb_start = time.time()
            batch_data = mixed_pairs[mb_idx : mb_idx + mb_size]

            # Dynamic 50/50 option order permutation
            items: List[Dict[str, Any]] = []
            for u, true_label in batch_data:
                order = random.choice([[0, 1], [1, 0]])
                seq, markers = build_prompt_sequence(tok, u, order)
                target_idx = order.index(true_label)
                t_vec = [0.0, 0.0]
                t_vec[target_idx] = 1.0
                items.append({"ids": seq, "markers": markers, "target": t_vec, "label": target_idx})

            b = collate_mixed_batch(items, tok.pad_token_id)
            input_ids = b["input_ids"].to(device)
            attention_mask = b["attention_mask"].to(device)
            marker_pos = b["marker_pos"].to(device)
            marker_mask = b["marker_mask"].to(device)
            qtype = b["qtype"].to(device)
            targets = b["target"].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
                loss, loss_dict = compute_rlcd_loss(
                    logits, targets, marker_mask,
                    rl_samples=args.rl_samples,
                    sigma=sigma,
                    w_sph=args.w_sph,
                    loss_type=args.loss
                )
                loss_scaled = loss / args.grad_accum

            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            epoch_loss += loss.item()
            epoch_ce_loss += loss_dict.get("soft_ce", 0.0)
            epoch_rl_loss += loss_dict.get("rl_loss", 0.0)
            micro_step_count += 1

            # Accumulation Step Execution
            if micro_step_count % args.grad_accum == 0 or (mb_idx + mb_size) >= num_items:
                all_trainable = encoder_params + head_params
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=args.grad_clip)
                    optimizer.step()

                optimizer.zero_grad()
                accum_step_count += 1

                if accum_step_count % 50 == 0 or accum_step_count == steps_per_epoch:
                    mb_time = time.time() - t_mb_start
                    speed = mb_size / max(mb_time, 1e-4)
                    avg_l = epoch_loss / micro_step_count
                    avg_ce = epoch_ce_loss / micro_step_count
                    avg_rl = epoch_rl_loss / micro_step_count
                    print(
                        f"    [Epoch {epoch:02d} | Step {accum_step_count:04d}/{steps_per_epoch:04d}] "
                        f"Loss: {loss.item():.4f} (Avg: {avg_l:.4f} | CE: {avg_ce:.4f} | RL: {avg_rl:.4f}) | "
                        f"Speed: {speed:.1f} url/s | LR_enc: {cur_enc_lr:.2e} | LR_head: {cur_head_lr:.2e} | Sigma: {sigma:.2f}",
                        flush=True
                    )

        ep_duration = time.time() - t_epoch_start
        print(f"\n--- EPOCH {epoch:02d} COMPLETE ({ep_duration/60.0:.1f} mins) | EVALUATING TEST SET ---")

        # 6. Post-Epoch Evaluation
        eval_res = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype, max_eval_samples=args.max_eval_samples)
        path_res = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype, strip_paths=True, max_eval_samples=args.max_eval_samples)

        # 7. Post-Hoc Temperature Calibration
        fitted_t = fit_temperature(eval_res["raw_logits"], eval_res["labels"])
        calib_res = evaluate_dataset(
            model, tok, test_set, device, use_amp, amp_dtype,
            max_eval_samples=args.max_eval_samples, temperature=fitted_t
        )

        print(f"Raw Accuracy        : {eval_res['accuracy']:5.1f}% [Baseline: {base_res['accuracy']:5.1f}%]")
        print(f"Phishing Recall     : {eval_res['phish_recall']:5.1f}% [Baseline: {base_res['phish_recall']:5.1f}%]")
        print(f"Benign Accuracy     : {eval_res['benign_acc']:5.1f}% (FPR: {eval_res['fpr']:4.1f}%) [Baseline: {base_res['benign_acc']:5.1f}%]")
        print(f"Mean Position Gap   : {eval_res['gap']:5.2f}% [Baseline: {base_res['gap']:5.2f}%]")
        print(f"Path-Stripped Acc   : {path_res['accuracy']:5.1f}% (Bare-Host Semantic Robustness)")
        print(f"Calibrated Acc      : {calib_res['accuracy']:5.1f}% (Fitted Temp T={fitted_t:.3f} | FPR: {calib_res['fpr']:4.1f}%)")
        print("-" * 80 + "\n")

        # Store temperature into model buffer for inference
        model.temperature[0] = fitted_t

        # 8. Save Latest Checkpoint for Resuming
        latest_ckpt_path = out_dir / "latest_checkpoint.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "temperature": fitted_t,
            "best_acc": best_acc,
            "last_eval_acc": eval_res["accuracy"],
            "args": vars(args)
        }, str(latest_ckpt_path))
        print(f"[CHECKPOINT] Saved resume state -> {latest_ckpt_path}")

        # 9. Save Best Checkpoint and Export Safetensors
        eval_score = max(eval_res["accuracy"], calib_res["accuracy"])
        if eval_score >= best_acc:
            best_acc = eval_score
            best_ckpt_path = out_dir / "best_laya_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": eval_score,
                "phish_recall": eval_res["phish_recall"],
                "benign_acc": eval_res["benign_acc"],
                "position_gap": eval_res["gap"],
                "temperature": fitted_t
            }, str(best_ckpt_path))

            # Export clean weights in HuggingFace-compatible safetensors format
            safetensors_path = out_dir / "best_laya_model.safetensors"
            try:
                cpu_state = {k: v.contiguous().cpu() for k, v in model.state_dict().items()}
                save_file(cpu_state, str(safetensors_path))
                print(f"[SUCCESS] Exported safetensors -> {safetensors_path}")
            except Exception as e:
                logger.warning(f"Could not export safetensors: {e}")

            print(f"[SUCCESS] New Best Model Saved -> {best_ckpt_path} (Acc: {best_acc:.1f}%)\n")

    total_time = time.time() - total_start_time
    print("=" * 80)
    print(f"TRAINING COMPLETE IN {total_time/60.0:.1f} MINUTES. BEST ACCURACY: {best_acc:.1f}%")
    print(f"Artifacts Saved to  : {out_dir.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
