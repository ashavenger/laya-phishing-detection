"""train_v3.py - Official Production Training Engine for Laya V3.

Integrates:
  1. ModernBERT-Large backbone with 2-layer Transformer Decision Head.
  2. Cross-order consistency loss (consistency_loss.py): enforces prompt-order invariance.
  3. Balanced mini-batch sampling: 50% Benign + 50% Phishing per step (zero class starvation).
  4. Structure-aware URL token budget fitting & redirect unmasking (urlprep.py).
  5. Warm-start from V2 checkpoint with differential learning rates (backbone 1e-5, head 4e-5).
  6. Automatic OOD probe evaluation on critical deep paths (e.g. accounts.google.com/ServiceLogin).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, roc_auc_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

import consistency_loss as cl
import urlprep as up

# -----------------------------------------------------------------------------
# LOGGING SETUP
# -----------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("LayaTrainV3")


# -----------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE
# -----------------------------------------------------------------------------
class DecisionModel(nn.Module):
    """Laya System 1 Decision Model: ModernBERT backbone + 2-layer Decision Head."""

    def __init__(self, encoder: Any, head_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder: Any = encoder
        d = int(getattr(encoder.config, "hidden_size", 1024))
        nhead = max(1, d // 64)
        layer = nn.TransformerEncoderLayer(
            d, nhead, 4 * d, dropout, batch_first=True, norm_first=True
        )
        self.head: Optional[nn.TransformerEncoder] = (
            nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False)
            if head_layers > 0
            else None
        )
        self.type_emb = nn.Embedding(3, d)
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer_lin1 = nn.Linear(d, d)
        self.scorer_act = nn.GELU()
        self.scorer_lin2 = nn.Linear(d, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            h = self.head(h, src_key_padding_mask=~attention_mask.bool())
        idx = marker_pos.clamp(min=0, max=max(0, h.size(1) - 1))[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        m = self.scorer_norm(m)
        m = self.scorer_act(self.scorer_lin1(m))
        logits = self.scorer_lin2(m).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)


# -----------------------------------------------------------------------------
# 2. PROMPT & BATCH SEQUENCE CONSTRUCTION
# -----------------------------------------------------------------------------
def compute_rlcd_loss(
    logits: torch.Tensor,
    target_slot: torch.Tensor,
    sigma: float = 0.3,
    w_sph: float = 0.75,
    rl_samples: int = 4,
) -> torch.Tensor:
    """Official Laya RLCD Objective: Soft Cross-Entropy + GRPO-style Policy Gradient with Spherical Scores."""
    target_one_hot = F.one_hot(target_slot, num_classes=logits.size(-1)).float()
    log_probs = F.log_softmax(logits, dim=-1)
    soft_ce = -(target_one_hot * log_probs).sum(-1).mean()

    if rl_samples <= 0 or sigma <= 1e-6:
        return soft_ce

    B, K = logits.shape
    noise = torch.randn(rl_samples, B, K, device=logits.device, dtype=logits.dtype) * sigma
    noise = noise - noise.mean(dim=-1, keepdim=True)
    noisy_logits = logits.unsqueeze(0) + noise
    noisy_probs = F.softmax(noisy_logits, dim=-1)
    noisy_log_probs = F.log_softmax(noisy_logits, dim=-1)

    target_exp = target_one_hot.unsqueeze(0)
    log_score = (target_exp * noisy_log_probs).sum(-1).clamp(min=-9.21)
    prob_norm = noisy_probs.norm(dim=-1).clamp_min(1e-9)
    sph_score = (target_exp * noisy_probs).sum(-1) / prob_norm
    rewards = log_score + w_sph * sph_score

    r_mean = rewards.mean(dim=0, keepdim=True)
    r_std = rewards.std(dim=0, keepdim=True).clamp_min(1e-6)
    advantages = (rewards - r_mean) / r_std

    base_log_probs = (target_one_hot * log_probs).sum(-1)
    rl_loss = -(advantages.mean(dim=0) * base_log_probs).mean()
    return soft_ce + rl_loss


def build_prompt_sequence(
    tok: Any,
    url: str,
    order: List[int],
    max_len: int = 512,
    head_max_len: int = 192,
) -> Tuple[List[int], List[int]]:
    """Builds token sequence adhering to official Laya format:
    [CLS] choice question: Is this URL legitimate or phishing? [SEP] [MASK] opt0 [MASK] opt1 [SEP] <url> [SEP]
    """
    opts = ["legitimate", "phishing"]
    head_ids = tok(
        "choice question: Is this URL legitimate or phishing?",
        add_special_tokens=False,
    )["input_ids"]
    opt_ids = [
        [tok.mask_token_id]
        + tok(
            " " + opts[i],
            add_special_tokens=False,
            truncation=True,
            max_length=48,
        )["input_ids"]
        for i in order
    ]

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

    room = max(0, max_len - len(ids) - 1)
    clean_url = url.replace(tok.mask_token, " ")
    fitted = up.fit_url_to_budget(clean_url, tok, room)
    url_tokens = tok(fitted.text, add_special_tokens=False)["input_ids"][:room]
    full_ids = (ids + url_tokens + [tok.sep_token_id])[:max_len]
    return full_ids, markers[:2]


def collate_order_batch(
    tok: Any,
    urls: Sequence[str],
    order: List[int],
    max_len: int = 512,
    qtype: int = 0,
) -> Dict[str, torch.Tensor]:
    """Pads dynamic sequence lengths and marker positions for a batch in a specific option order."""
    seqs = [build_prompt_sequence(tok, u, order, max_len=max_len) for u in urls]
    b_size = len(seqs)
    pad_id = getattr(tok, "pad_token_id", 0) or 0
    max_l = max(len(s[0]) for s in seqs)

    input_ids = torch.full((b_size, max_l), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((b_size, max_l), dtype=torch.long)
    marker_pos = torch.zeros((b_size, 2), dtype=torch.long)

    for i, (ids, mk) in enumerate(seqs):
        length = len(ids)
        input_ids[i, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :length] = 1
        marker_pos[i, 0] = mk[0]
        marker_pos[i, 1] = mk[1]

    marker_mask = torch.ones((b_size, 2), dtype=torch.bool)
    qtype_tensor = torch.full((b_size,), qtype, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "marker_pos": marker_pos,
        "marker_mask": marker_mask,
        "qtype": qtype_tensor,
    }


# -----------------------------------------------------------------------------
# 3. BALANCED DATA LOADER (50% BENIGN / 50% PHISHING)
# -----------------------------------------------------------------------------
class BalancedBatchSampler:
    """Draws equal numbers of benign and phishing URLs per batch to prevent class starvation."""

    def __init__(
        self,
        benign_urls: List[str],
        phish_urls: List[str],
        batch_size: int,
        seed: int = 13,
    ):
        self.benign_urls = list(benign_urls)
        self.phish_urls = list(phish_urls)
        self.batch_size = batch_size
        self.half_b = batch_size // 2
        self.rng = random.Random(seed)
        self.num_batches = max(len(self.benign_urls), len(self.phish_urls)) // self.half_b

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        b_pool = list(self.benign_urls)
        p_pool = list(self.phish_urls)
        self.rng.shuffle(b_pool)
        self.rng.shuffle(p_pool)

        b_idx = 0
        p_idx = 0

        for _ in range(self.num_batches):
            if b_idx + self.half_b > len(b_pool):
                self.rng.shuffle(b_pool)
                b_idx = 0
            if p_idx + self.half_b > len(p_pool):
                self.rng.shuffle(p_pool)
                p_idx = 0

            b_samples = b_pool[b_idx : b_idx + self.half_b]
            p_samples = p_pool[p_idx : p_idx + self.half_b]
            b_idx += self.half_b
            p_idx += self.half_b

            # Interleave or pair samples: labels 0 for benign, 1 for phish
            batch_urls = b_samples + p_samples
            batch_labels = [0] * len(b_samples) + [1] * len(p_samples)

            # Shuffle within batch
            perm = list(range(len(batch_urls)))
            self.rng.shuffle(perm)
            shuffled_urls = [batch_urls[i] for i in perm]
            shuffled_labels = [batch_labels[i] for i in perm]

            yield shuffled_urls, shuffled_labels


# -----------------------------------------------------------------------------
# 4. CRITICAL OUT-OF-DISTRIBUTION PROBES
# -----------------------------------------------------------------------------
OOD_PROBES = [
    ("https://accounts.google.com/ServiceLogin", 0, "Google Auth Portal"),
    ("https://github.com/torvalds/linux/commit/80b551db8f8046", 0, "GitHub Commit"),
    ("https://www.paypal.com/signin?returnUri=%2Fmyaccount%2Fsummary", 0, "PayPal Signin"),
    ("https://docs.aws.amazon.com/s3/index.html", 0, "AWS S3 Docs"),
    ("https://appleid.apple.com/sign-in", 0, "Apple ID Portal"),
    ("https://paypal.com.account-verification-notice.top/login.php", 1, "Brand Impersonation Phish"),
    ("http://192.168.1.1:8080/secure/bank/index.html", 1, "IP Host Phish"),
    ("https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc", 1, "QR Redirector Phish"),
]


def run_ood_probes(
    model: DecisionModel,
    tok: Any,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """Evaluates the model on the critical OOD probe set and logs predictions."""
    model.eval()
    logger.info("--- Out-of-Distribution Critical Probe Audit ---")
    correct = 0
    with torch.no_grad():
        for url, expected_label, desc in OOD_PROBES:
            feeds_a = collate_order_batch(tok, [url], [0, 1])
            feeds_b = collate_order_batch(tok, [url], [1, 0])
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                t_a = {k: v.to(device) for k, v in feeds_a.items()}
                t_b = {k: v.to(device) for k, v in feeds_b.items()}
                z_a = model(**t_a)[0]
                z_b = model(**t_b)[0]

            # In order A [legit, phish]: slot 1 is phish
            p_a = float(F.softmax(z_a, dim=-1)[1])
            # In order B [phish, legit]: slot 0 is phish
            p_b = float(F.softmax(z_b, dim=-1)[0])
            p_phish = 0.5 * (p_a + p_b)

            pred_label = 1 if p_phish >= 0.5 else 0
            status = "PASS [OK]" if pred_label == expected_label else "FAIL [X]"
            if pred_label == expected_label:
                correct += 1

            cat = "BENIGN" if expected_label == 0 else "PHISH"
            logger.info(
                f"  [{status}] {desc:24s} | True: {cat} | P(phish)={p_phish:.4f} | URL: {url[:60]}"
            )

    logger.info(f"OOD Probe Score: {correct}/{len(OOD_PROBES)} ({correct/len(OOD_PROBES):.1%})\n")


# -----------------------------------------------------------------------------
# 5. VALIDATION EVALUATION
# -----------------------------------------------------------------------------
def evaluate_validation(
    model: DecisionModel,
    tok: Any,
    val_urls: List[str],
    val_labels: List[int],
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Runs full validation evaluation over genuine held-out URLs."""
    model.eval()
    all_probs: List[float] = []
    all_targets: List[int] = []
    pos_gaps: List[float] = []

    with torch.no_grad():
        for i in range(0, len(val_urls), batch_size):
            u_batch = val_urls[i : i + batch_size]
            y_batch = val_labels[i : i + batch_size]

            feeds_a = collate_order_batch(tok, u_batch, [0, 1])
            feeds_b = collate_order_batch(tok, u_batch, [1, 0])

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                t_a = {k: v.to(device) for k, v in feeds_a.items()}
                t_b = {k: v.to(device) for k, v in feeds_b.items()}
                z_a = model(**t_a)
                z_b = model(**t_b)

            p_a = F.softmax(z_a, dim=-1)[:, 1].cpu().numpy()
            p_b = F.softmax(z_b, dim=-1)[:, 0].cpu().numpy()
            p_symmetrized = 0.5 * (p_a + p_b)

            gap = float(np.mean(np.abs(p_a - p_b)))
            pos_gaps.append(gap)
            all_probs.extend(p_symmetrized.tolist())
            all_targets.extend(y_batch)

    p_arr = np.array(all_probs)
    y_arr = np.array(all_targets)

    val_auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.5
    val_brier = float(brier_score_loss(y_arr, p_arr))
    mean_gap = float(np.mean(pos_gaps))

    preds = (p_arr >= 0.5).astype(int)
    acc = float(np.mean(preds == y_arr))

    b_idx = y_arr == 0
    fpr = float(np.mean(preds[b_idx] == 1)) if b_idx.any() else 0.0

    p_idx = y_arr == 1
    fnr = float(np.mean(preds[p_idx] == 0)) if p_idx.any() else 0.0

    return {
        "val_auc": val_auc,
        "val_brier": val_brier,
        "val_acc": acc,
        "val_fpr": fpr,
        "val_fnr": fnr,
        "position_gap": mean_gap,
    }


# -----------------------------------------------------------------------------
# 6. MAIN TRAINING LOOP
# -----------------------------------------------------------------------------
def train(
    train_parquet: str,
    val_parquet: str,
    out_dir: str,
    base_dir: Optional[str] = None,
    warmstart_path: Optional[str] = None,
    epochs: int = 2,
    batch_size: int = 64,
    lr_backbone: float = 1.0e-5,
    lr_head: float = 4.0e-5,
    cons_lam: float = 0.5,
    loss_type: str = "rlcd",
    grad_accum: int = 1,
    seed: int = 13,
    device_str: str = "auto",
    grad_ckpt: bool = True,
) -> None:
    # 1. Device configuration
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    logger.info(f"Target Device: {device} | Precision: {amp_dtype}")

    # 2. Tokenizer & Encoder Setup
    if not base_dir:
        hf = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
        if hf.exists():
            snaps = list(hf.glob("*"))
            if snaps:
                base_dir = str(snaps[0])

    if not base_dir or not Path(base_dir).exists():
        raise FileNotFoundError(
            f"Could not locate base ModernBERT directory at {base_dir}. Pass --base-dir explicitly."
        )

    b_path = Path(base_dir)
    tok_dir = b_path / "tokenizer" if (b_path / "tokenizer").exists() else b_path
    enc_dir = b_path / "encoder" if (b_path / "encoder").exists() else b_path

    logger.info(f"Loading Tokenizer from: {tok_dir}")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    logger.info(f"Loading Encoder Config from: {enc_dir}")
    ecfg = AutoConfig.from_pretrained(str(enc_dir))
    encoder = AutoModel.from_config(ecfg)
    if grad_ckpt and hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled on ModernBERT encoder.")

    model = DecisionModel(encoder, head_layers=2).to(device)

    # 3. Base Backbone / Checkpoint Setup
    if warmstart_path and Path(warmstart_path).exists():
        logger.info(f"Loading weights from checkpoint: {warmstart_path}")
        sd = torch.load(warmstart_path, map_location="cpu")
        if isinstance(sd, dict):
            for k in ("model_state_dict", "state_dict", "model"):
                if k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(
            f"Loaded weights (missing={len(missing)}, unexpected={len(unexpected)})"
        )
    elif (b_path / "model.safetensors").exists():
        st_path = b_path / "model.safetensors"
        from safetensors.torch import load_file
        logger.info(f"Loading base pretrained ModernBERT backbone from {st_path}...")
        sd = load_file(str(st_path))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(
            f"Loaded base backbone weights (missing={len(missing)}, unexpected={len(unexpected)})"
        )
    else:
        logger.info("Initializing model from scratch (no weights found).")

    # 4. Load Training and Validation Parquets
    logger.info(f"Loading training data from: {train_parquet}")
    df_train = pd.read_parquet(train_parquet)
    b_train = df_train[df_train["label"] == 0]["url"].dropna().tolist()
    p_train = df_train[df_train["label"] == 1]["url"].dropna().tolist()
    logger.info(
        f"Train Corpus Loaded: {len(b_train):,} Benign | {len(p_train):,} Phishing URLs (Total: {len(df_train):,})"
    )

    logger.info(f"Loading validation data from: {val_parquet}")
    df_val = pd.read_parquet(val_parquet)
    val_urls = df_val["url"].dropna().tolist()
    val_labels = df_val["label"].astype(int).tolist()
    logger.info(f"Validation Corpus Loaded: {len(val_urls):,} URLs")

    # 5. Optimizer & Parameter Groups
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    sampler = BalancedBatchSampler(b_train, p_train, batch_size=batch_size, seed=seed)
    total_steps = len(sampler) * epochs // grad_accum
    warmup_steps = int(total_steps * 0.10)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Initial OOD baseline check
    run_ood_probes(model, tok, device, amp_dtype)

    best_auc = 0.0
    global_step = 0
    t0 = time.time()

    # 6. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_ce = 0.0
        epoch_cons = 0.0
        batch_count = 0

        logger.info(f"=== Starting Epoch {epoch}/{epochs} ({len(sampler)} steps) ===")
        optimizer.zero_grad()

        for step, (batch_urls, batch_labels) in enumerate(sampler, 1):
            y_tensor = torch.tensor(batch_labels, dtype=torch.long, device=device)

            # Order A: [legit, phish] -> slot 0=legit, slot 1=phish
            feeds_a = collate_order_batch(tok, batch_urls, [0, 1])
            # Order B: [phish, legit] -> slot 0=phish, slot 1=legit
            feeds_b = collate_order_batch(tok, batch_urls, [1, 0])

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                t_a = {k: v.to(device) for k, v in feeds_a.items()}
                t_b = {k: v.to(device) for k, v in feeds_b.items()}
                z_a = model(**t_a)
                z_b = model(**t_b)

                base_fn = compute_rlcd_loss if loss_type == "rlcd" else None
                loss, metrics = cl.cross_order_loss(z_a, z_b, y_tensor, base_loss=base_fn, lam=cons_lam)
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            if step % grad_accum == 0 or step == len(sampler):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss += loss.item() * grad_accum
            epoch_ce += metrics["ce"].item()
            epoch_cons += metrics["cons"].item()
            batch_count += 1

            if step % 250 == 0 or step == len(sampler):
                cur_lr_b = optimizer.param_groups[0]["lr"]
                cur_lr_h = optimizer.param_groups[1]["lr"]
                logger.info(
                    f"Epoch [{epoch}/{epochs}] Step [{step}/{len(sampler)}] | "
                    f"Loss: {epoch_loss/batch_count:.4f} (CE: {epoch_ce/batch_count:.4f}, Cons: {epoch_cons/batch_count:.4f}) | "
                    f"LR: b={cur_lr_b:.2e}, h={cur_lr_h:.2e}"
                )

            if step % 2500 == 0:
                ckpt_p = out_p / f"checkpoint_step_{step}.pt"
                torch.save(
                    {"epoch": epoch, "step": step, "model_state_dict": model.state_dict()},
                    ckpt_p,
                )
                logger.info(f"Saved periodic checkpoint: {ckpt_p}")

        # 7. End-of-Epoch Evaluation
        logger.info(f"--- Running Validation for Epoch {epoch} ---")
        val_metrics = evaluate_validation(
            model, tok, val_urls, val_labels, batch_size=batch_size, device=device, amp_dtype=amp_dtype
        )
        logger.info(
            f"Epoch {epoch} Results | "
            f"Val AUC: {val_metrics['val_auc']:.5f} | "
            f"Brier: {val_metrics['val_brier']:.5f} | "
            f"Acc: {val_metrics['val_acc']:.2%} | "
            f"FPR: {val_metrics['val_fpr']:.2%} | "
            f"FNR: {val_metrics['val_fnr']:.2%} | "
            f"Order Gap: {val_metrics['position_gap']:.5f}"
        )

        # Run OOD probe check
        run_ood_probes(model, tok, device, amp_dtype)

        # Save Best Checkpoint
        if val_metrics["val_auc"] > best_auc:
            best_auc = val_metrics["val_auc"]
            save_path = out_p / "best_laya_v3_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "config": {
                        "head_layers": 2,
                        "cons_lam": cons_lam,
                        "lr_backbone": lr_backbone,
                        "lr_head": lr_head,
                        "batch_size": batch_size,
                    },
                },
                save_path,
            )
            logger.info(f"--> Saved New Best Model Checkpoint to: {save_path}")

    elapsed = time.time() - t0
    logger.info(f"Training Complete in {elapsed/60:.2f} minutes! Best Val AUC: {best_auc:.5f}")


# -----------------------------------------------------------------------------
# 7. CLI ENTRYPOINT
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Laya V3 Unified Production Trainer")
    parser.add_argument("--train-data", default="laya_v3/english_train_v3.parquet", help="Path to V3 train parquet")
    parser.add_argument("--val-data", default="laya_v3/english_val_v3.parquet", help="Path to V3 val parquet")
    parser.add_argument("--out-dir", default="laya_v3/output", help="Directory to save model checkpoints")
    parser.add_argument("--base-dir", default=None, help="Path to local ModernBERT snapshot")
    parser.add_argument("--warmstart", default="laya_v2_output/best_laya_model.pt", help="Path to V2 checkpoint")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size per forward pass")
    parser.add_argument("--lr-backbone", type=float, default=1.0e-5, help="Learning rate for ModernBERT")
    parser.add_argument("--lr-head", type=float, default=4.0e-5, help="Learning rate for Decision Head")
    parser.add_argument("--cons-lam", type=float, default=0.5, help="Weight for cross-order consistency loss")
    parser.add_argument("--loss", choices=["rlcd", "ce"], default="rlcd", help="Base loss objective: official Laya RLCD (GRPO + Spherical) or CE")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--seed", type=int, default=13, help="Random seed")
    parser.add_argument("--device", default="auto", help="cuda | cpu | auto")
    args = parser.parse_args()

    train(
        train_parquet=args.train_data,
        val_parquet=args.val_data,
        out_dir=args.out_dir,
        base_dir=args.base_dir,
        warmstart_path=args.warmstart,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        cons_lam=args.cons_lam,
        loss_type=args.loss,
        grad_accum=args.grad_accum,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
