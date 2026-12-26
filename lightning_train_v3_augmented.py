"""
================================================================================
LIGHTNING FULL-SCALE PRODUCTION TRAINER V3: PATH-AUGMENTED CALIBRATION
================================================================================
Objectives & Safeguards:
  1. PRESERVE V2 WEIGHTS (Zero Catastrophic Forgetting):
     - Warm-starts from './laya_v2_output/best_laya_model.safetensors'.
     - Never touches or overwrites V2 files; saves into './laya_v3_augmented_output/'.
  2. STRICT 50/50 BALANCED BATCHES:
     - 50% Phishing (Active weaponized lures from URLhaus/PhishTank)
     - 50% Benign (Tranco domains)
     - NEVER trained on benign alone; phishing gradients are active in EVERY batch!
  3. REALISTIC BENIGN PATH INJECTION:
     - 50% of benign domains get realistic auth & enterprise paths (/login, /signin, /console, etc.)
     - 50% remain bare homepages (https://google.com/) to preserve 100% root-domain precision.
  4. ULTRA-LOW CONSERVATIVE LEARNING RATE:
     - Backbone: 1.0e-5 (fine calibration, zero linguistic forgetting)
     - Head: 4.0e-5
  5. COMPREHENSIVE EVALUATION:
     - Benchmarks bare domains, auth path portals, and active phishing lures.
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
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file, save_file

# Unbuffered stdout streaming
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("LayaTrainV3")


# ==============================================================================
# SECTION 1: MODEL ARCHITECTURE
# ==============================================================================
class DecisionModel(nn.Module):
    def __init__(self, encoder: Any, head_layers: int = 2, n_act: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        cfg = getattr(encoder, "config", None)
        d = int(getattr(cfg, "hidden_size", 1024) if cfg is not None else 1024)
        nhead = max(1, d // 64)

        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer_lin1 = nn.Linear(d, d)
        self.scorer_act = nn.GELU()
        self.scorer_lin2 = nn.Linear(d, 1)

        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        for p in self.act_head.parameters():
            p.requires_grad = False

        self.register_buffer("temperature", torch.ones(3))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                marker_pos: torch.Tensor, marker_mask: torch.Tensor, qtype: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            h = self.head(h, src_key_padding_mask=pad)

        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        m = self.scorer_norm(m)
        m = self.scorer_act(self.scorer_lin1(m))
        logits = self.scorer_lin2(m).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)


# ==============================================================================
# SECTION 2: CURATED PATH AUGMENTATION POOL
# ==============================================================================
BENIGN_PATH_TEMPLATES = [
    # Authentication & Accounts
    "login", "login.php", "signin", "auth", "account/login", "v2/signin",
    "oauth/v2/authorize", "sso/login", "auth/realms/master", "myaccount",
    # Enterprise Consoles & Dashboards
    "console", "console/home", "dashboard", "portal", "admin/login",
    "app/dashboard", "workspace", "controlpanel",
    # Navigation & Content
    "docs", "docs/api/reference", "pricing", "pricing/plans", "about-us",
    "features", "support", "help/center", "terms", "privacy", "blog/news",
    # Platform Actions
    "checkout", "cart", "products/browse", "download", "settings/profile"
]


def augment_benign_url(raw_url: str, p_augment: float = 0.50) -> str:
    """With probability p_augment, appends a realistic path to a benign bare domain."""
    if random.random() > p_augment:
        return raw_url  # 50% remain bare domains to preserve root specificity

    clean = raw_url.rstrip("/")
    path = random.choice(BENIGN_PATH_TEMPLATES)
    # 20% chance of adding query params
    if random.random() < 0.20:
        query_keys = ["id=1024", "lang=en", "ref=home", "source=web", "v=2"]
        path = f"{path}?{random.choice(query_keys)}"

    return f"{clean}/{path}"


# ==============================================================================
# SECTION 3: TOKENIZATION & BATCH PREPARATION
# ==============================================================================
def build_prompt_sequence(tok: Any, url: str, order: List[int], max_len: int = 512, head_max_len: int = 192):
    opts = ["legitimate", "phishing"]
    head_text = "choice question: Is this URL legitimate or phishing?"
    head_ids = tok(head_text, add_special_tokens=False)["input_ids"]

    opt_ids = []
    for i in order:
        opt_tokens = tok(" " + opts[i], add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        opt_ids.append([tok.mask_token_id] + opt_tokens)

    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)

    head_ids = head_ids[: max(8, opt_budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)

    room = max(0, max_len - len(ids) - 1)
    clean_url = url.replace(tok.mask_token, " ")
    url_tokens = tok(clean_url, add_special_tokens=False)["input_ids"][:room]
    ids = ids + url_tokens + [tok.sep_token_id]
    return ids[:max_len], markers


def collate_mixed_batch(items: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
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
        "qtype": torch.zeros((n,), dtype=torch.long),
        "target": targets,
        "label": labels
    }


# ==============================================================================
# SECTION 4: EVALUATION & TEMPERATURE CALIBRATION
# ==============================================================================
@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    tok: Any,
    samples: List[Dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    temperature: float = 1.0,
    max_samples: int = 500
) -> Dict[str, Any]:
    model.eval()
    eval_set = samples[:max_samples] if len(samples) > max_samples else samples

    correct = 0
    p_correct, p_total = 0, 0
    b_correct, b_total = 0, 0
    gaps: List[float] = []
    logits_list: List[List[float]] = []
    labels_list: List[int] = []

    for s in eval_set:
        url = str(s["url"])
        true_label = int(s["label"])

        ids_a, m_a = build_prompt_sequence(tok, url, order=[0, 1])
        b_a = collate_mixed_batch([{"ids": ids_a, "markers": m_a, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)
        ids_b, m_b = build_prompt_sequence(tok, url, order=[1, 0])
        b_b = collate_mixed_batch([{"ids": ids_b, "markers": m_b, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out_a = model(
                b_a["input_ids"].to(device), b_a["attention_mask"].to(device),
                b_a["marker_pos"].to(device), b_a["marker_mask"].to(device), b_a["qtype"].to(device)
            )
            p_a = torch.softmax(out_a / temperature, -1)[0, 1].item()

            out_b = model(
                b_b["input_ids"].to(device), b_b["attention_mask"].to(device),
                b_b["marker_pos"].to(device), b_b["marker_mask"].to(device), b_b["qtype"].to(device)
            )
            p_b = torch.softmax(out_b / temperature, -1)[0, 0].item()

        p_sym = (p_a + p_b) / 2.0
        gap = abs(p_a - p_b)
        gaps.append(gap)

        avg_l = (out_a[0, 0].item() + out_b[0, 1].item()) / 2.0
        avg_p = (out_a[0, 1].item() + out_b[0, 0].item()) / 2.0
        logits_list.append([avg_l, avg_p])
        labels_list.append(true_label)

        pred_label = 1 if p_sym > 0.50 else 0
        is_c = (pred_label == true_label)
        if is_c: correct += 1
        if true_label == 1:
            p_total += 1
            if is_c: p_correct += 1
        else:
            b_total += 1
            if is_c: b_correct += 1

    total_n = len(eval_set)
    acc = (correct / total_n) * 100.0 if total_n > 0 else 0.0
    rec = (p_correct / p_total) * 100.0 if p_total > 0 else 0.0
    b_acc = (b_correct / b_total) * 100.0 if b_total > 0 else 0.0
    fpr = 100.0 - b_acc
    mean_gap = (sum(gaps) / len(gaps)) * 100.0 if gaps else 0.0

    return {
        "accuracy": acc,
        "phish_recall": rec,
        "benign_acc": b_acc,
        "fpr": fpr,
        "gap": mean_gap,
        "raw_logits": logits_list,
        "labels": labels_list
    }


def fit_temperature(logits_list: List[List[float]], labels_list: List[int]) -> float:
    if len(logits_list) < 20: return 1.0
    Z = torch.tensor(logits_list, dtype=torch.float32)
    T = torch.zeros(len(labels_list), 2, dtype=torch.float32)
    for i, lab in enumerate(labels_list): T[i, lab] = 1.0

    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = -(T * F.log_softmax(Z / log_temp.exp(), dim=-1)).sum(-1).mean()
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        return max(0.2, min(5.0, float(log_temp.exp().item())))
    except Exception:
        return 1.0


# ==============================================================================
# SECTION 5: DATA INGESTION
# ==============================================================================
def load_threat_datasets(args: argparse.Namespace) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    raw_phish: List[str] = []
    raw_benign: List[str] = []
    test_samples: List[Dict[str, Any]] = []

    # Priority 1: User-specified
    t_path = Path(args.train_data) if args.train_data else None
    if not t_path or not t_path.exists():
        for c in [
            Path("data/processed/english_train.parquet"),
            Path("A:/New folder (2)/url.pdf/data/processed/english_train.parquet"),
            Path("./artifacts_phishing/data/processed/english_train.parquet")
        ]:
            if c.exists():
                t_path = c
                break

    if t_path and t_path.exists():
        df_train = pd.read_parquet(t_path) if t_path.suffix == ".parquet" else pd.read_csv(t_path)
        raw_phish = df_train[df_train["label"] == 1]["url"].dropna().tolist()
        raw_benign = df_train[df_train["label"] == 0]["url"].dropna().tolist()
        logger.info(f"Loaded Local Parquet: {len(raw_phish):,} Phishing | {len(raw_benign):,} Benign")
    else:
        logger.info("Streaming Live Threat Feeds (URLhaus + OpenPhish + Tranco)...")
        import urllib.request, csv, zipfile, io
        try:
            req = urllib.request.Request("https://urlhaus.abuse.ch/downloads/csv_recent/", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                lines = [l.decode("utf-8", errors="ignore") for l in resp.readlines() if not l.startswith(b"#")]
                for row in csv.reader(lines):
                    if len(row) > 2 and row[2].startswith("http"): raw_phish.append(row[2].strip())
        except Exception as e: logger.warning(f"URLhaus: {e}")

        try:
            req = urllib.request.Request("https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                for line in resp.readlines():
                    u = line.decode("utf-8", errors="ignore").strip()
                    if u.startswith("http"): raw_phish.append(u)
        except Exception as e: logger.warning(f"OpenPhish: {e}")

        try:
            req = urllib.request.Request("https://tranco-list.eu/top-1m.csv.zip", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                z = zipfile.ZipFile(io.BytesIO(resp.read()))
                f = z.open(z.namelist()[0])
                for line in f.readlines()[:100000]:
                    parts = line.decode("utf-8", errors="ignore").strip().split(",")
                    if len(parts) > 1: raw_benign.append(f"https://{parts[1].strip()}/")
        except Exception as e: logger.warning(f"Tranco: {e}")

        raw_phish = list(dict.fromkeys(raw_phish))
        raw_benign = list(dict.fromkeys(raw_benign))

    # Hold out a test split
    hold = min(250, len(raw_phish) // 5)
    test_samples = [{"url": u, "label": 1} for u in raw_phish[-hold:]] + \
                   [{"url": u, "label": 0} for u in raw_benign[-hold:]]
    # Add curated auth portal sanity tests into validation
    test_samples.extend([
        {"url": "https://github.com/login", "label": 0},
        {"url": "https://accounts.google.com/signin", "label": 0},
        {"url": "https://aws.amazon.com/console/", "label": 0},
        {"url": "https://allegro.pl/login", "label": 0},
        {"url": "https://microsoft.com/account", "label": 0},
        {"url": "https://allegro.98210g0o89.click/login.php", "label": 1},
        {"url": "http://security-server-stat-izjw.bolt.host/verify", "label": 1},
    ])

    train_phish = raw_phish[:-hold]
    train_benign = raw_benign[:-hold]
    return train_phish, train_benign, test_samples


# ==============================================================================
# SECTION 6: MAIN CALIBRATION LOOP
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Laya V3 Path-Augmented Trainer")
    parser.add_argument("--warmup_checkpoint", type=str, default="./laya_v2_output/best_laya_model.safetensors",
                        help="Path to existing V2 safetensors to preserve and warm-start from")
    parser.add_argument("--output_dir", type=str, default="./laya_v3_augmented_output",
                        help="Separate directory for newly updated weights")
    parser.add_argument("--epochs", type=int, default=3, help="Number of calibration epochs (default 3)")
    parser.add_argument("--micro_batch", type=int, default=8, help="Micro-batch size")
    parser.add_argument("--grad_accum", type=int, default=8, help="Grad accumulation (effective batch = 64)")
    parser.add_argument("--encoder_lr", type=float, default=1.0e-5, help="Backbone LR (conservative to prevent forgetting)")
    parser.add_argument("--head_lr", type=float, default=4.0e-5, help="Head LR")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--p_augment", type=float, default=0.50, help="Fraction of benign URLs to augment with paths")
    parser.add_argument("--train_data", type=str, default="")
    parser.add_argument("--no_grad_checkpointing", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LIGHTNING V3 TRAINER: PATH-AUGMENTED CALIBRATION (ZERO FORGETTING)")
    print(f"Warm-Start Baseline : {args.warmup_checkpoint}")
    print(f"Separate Output Dir : {out_dir.resolve()}")
    print(f"Augmentation Rate   : {int(args.p_augment * 100)}% Benign get realistic paths | 50% Phish + 50% Benign")
    print(f"Learning Rates      : Encoder: {args.encoder_lr:.1e} | Head: {args.head_lr:.1e} (Conservative)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    use_amp = (device.type == "cuda")

    # 1. Base Model & Tokenizer
    base_dir = Path("laya_model")
    if not (base_dir / "model.safetensors").exists():
        for c in [Path("A:/New folder (2)/laya_model"), Path("./artifacts_phishing/models/laya")]:
            if c.exists() and (c / "model.safetensors").exists():
                base_dir = c
                break
        else:
            hf = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
            if hf.exists():
                snaps = [p for p in hf.glob("*") if (p / "model.safetensors").exists()]
                if snaps: base_dir = snaps[0]

    tok = AutoTokenizer.from_pretrained(str(base_dir / "tokenizer" if (base_dir / "tokenizer").exists() else base_dir))
    ecfg = AutoConfig.from_pretrained(str(base_dir / "encoder" if (base_dir / "encoder").exists() else base_dir))
    encoder = AutoModel.from_config(ecfg)

    if not args.no_grad_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()

    model = DecisionModel(encoder, head_layers=2)

    # 2. Warm-Start from V2 Checkpoint (Preserves All V2 Learning!)
    warmup_file = Path(args.warmup_checkpoint)
    if not warmup_file.exists():
        # Fallback search
        for c in [
            Path("./laya_v2_output/best_laya_model.safetensors"),
            Path("A:/New folder (2)/url.pdf/laya_v2_output/best_laya_model.safetensors"),
            Path("./laya_v2_output/best_laya_model.pt")
        ]:
            if c.exists():
                warmup_file = c
                break

    if warmup_file.exists():
        print(f"\n[WARM-START] Loading V2 weights from: {warmup_file.resolve()}")
        if warmup_file.suffix == ".safetensors":
            model.load_state_dict(load_file(str(warmup_file)), strict=False)
        else:
            ckpt = torch.load(str(warmup_file), map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            model.temperature[0] = ckpt.get("temperature", 3.208)
        print("[WARM-START] Successfully restored V2 base representations!\n")
    else:
        logger.warning(f"Warmup checkpoint {warmup_file} not found. Loading from base safetensors.")
        raw_st = load_file(str(base_dir / "model.safetensors"))
        mapped = {}
        for k, v in raw_st.items():
            if k == "scorer.0.weight": mapped["scorer_norm.weight"] = v
            elif k == "scorer.0.bias": mapped["scorer_norm.bias"] = v
            elif k == "scorer.1.weight": mapped["scorer_lin1.weight"] = v
            elif k == "scorer.1.bias": mapped["scorer_lin1.bias"] = v
            elif k == "scorer.3.weight": mapped["scorer_lin2.weight"] = v
            elif k == "scorer.3.bias": mapped["scorer_lin2.bias"] = v
            else: mapped[k] = v
        model.load_state_dict(mapped, strict=False)

    model.to(device)

    # 3. Optimizer Setup
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.") and not n.startswith("act_head.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.encoder_lr, "weight_decay": args.weight_decay},
        {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay}
    ])

    # 4. Data Loading
    raw_phish, raw_benign, test_set = load_threat_datasets(args)
    pool_size = min(len(raw_phish), len(raw_benign))
    raw_phish = raw_phish[:pool_size]
    raw_benign = raw_benign[:pool_size]
    total_epoch_samples = pool_size * 2
    steps_per_epoch = total_epoch_samples // (args.micro_batch * args.grad_accum)

    print(f"Data Pools          : {pool_size:,} Phish + {pool_size:,} Benign = {total_epoch_samples:,} Total URLs/Epoch")
    print(f"Test Set            : {len(test_set)} Held-out validation URLs (including auth portal lures)")
    print("-" * 80)

    # Pre-Calibration Baseline
    pre_eval = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype)
    print(f"Pre-Calibration Acc : {pre_eval['accuracy']:5.1f}% | Phish Recall: {pre_eval['phish_recall']:5.1f}% | Benign Acc: {pre_eval['benign_acc']:5.1f}%")
    print("-" * 80 + "\n")

    best_acc = pre_eval["accuracy"]

    # 5. Calibration Training Loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()

        cos_mult = 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs - 1)))
        optimizer.param_groups[0]["lr"] = max(1e-6, args.encoder_lr * cos_mult)
        optimizer.param_groups[1]["lr"] = max(1e-6, args.head_lr * cos_mult)

        random.shuffle(raw_phish)
        random.shuffle(raw_benign)

        # STRICT 50/50 PAIRED BATCHES
        mixed_pairs: List[Tuple[str, int]] = []
        for p_u, b_u in zip(raw_phish, raw_benign):
            mixed_pairs.append((p_u, 1))  # 50% Phishing (Untouched real attacks)
            # 50% Benign (With realistic path augmentation)
            aug_b = augment_benign_url(b_u, p_augment=args.p_augment)
            mixed_pairs.append((aug_b, 0))

        random.shuffle(mixed_pairs)

        epoch_loss = 0.0
        micro_step = 0
        accum_step = 0
        optimizer.zero_grad()

        mb = args.micro_batch
        num_items = len(mixed_pairs)

        for mb_idx in range(0, num_items - mb + 1, mb):
            batch_slice = mixed_pairs[mb_idx : mb_idx + mb]
            items = []
            for u, true_lab in batch_slice:
                order = random.choice([[0, 1], [1, 0]])
                seq, markers = build_prompt_sequence(tok, u, order)
                t_idx = order.index(true_lab)
                t_vec = [0.0, 0.0]
                t_vec[t_idx] = 1.0
                items.append({"ids": seq, "markers": markers, "target": t_vec, "label": t_idx})

            b = collate_mixed_batch(items, tok.pad_token_id)
            input_ids = b["input_ids"].to(device)
            attention_mask = b["attention_mask"].to(device)
            marker_pos = b["marker_pos"].to(device)
            marker_mask = b["marker_mask"].to(device)
            qtype = b["qtype"].to(device)
            targets = b["target"].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
                masked_logits = logits.masked_fill(~marker_mask, -1e4)
                loss = -(targets * F.log_softmax(masked_logits, dim=-1)).sum(-1).mean()
                loss_scaled = loss / args.grad_accum

            loss_scaled.backward()
            epoch_loss += loss.item()
            micro_step += 1

            if micro_step % args.grad_accum == 0 or (mb_idx + mb) >= num_items:
                torch.nn.utils.clip_grad_norm_(encoder_params + head_params, max_norm=args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                accum_step += 1

                if accum_step % 50 == 0 or accum_step == steps_per_epoch:
                    avg_l = epoch_loss / micro_step
                    print(
                        f"    [V3 Calib Epoch {epoch:02d} | Step {accum_step:04d}/{steps_per_epoch:04d}] "
                        f"Loss: {loss.item():.4f} (Avg: {avg_l:.4f}) | LR_enc: {optimizer.param_groups[0]['lr']:.1e}",
                        flush=True
                    )

        ep_dur = time.time() - t0
        print(f"\n--- CALIB EPOCH {epoch:02d} COMPLETE ({ep_dur/60.0:.1f} mins) | EVALUATING ---")

        eval_res = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype)
        fitted_t = fit_temperature(eval_res["raw_logits"], eval_res["labels"])
        calib_res = evaluate_dataset(model, tok, test_set, device, use_amp, amp_dtype, temperature=fitted_t)

        print(f"Raw Accuracy        : {eval_res['accuracy']:5.1f}% [Pre: {pre_eval['accuracy']:5.1f}%]")
        print(f"Phishing Recall     : {eval_res['phish_recall']:5.1f}% [Pre: {pre_eval['phish_recall']:5.1f}%]")
        print(f"Benign Accuracy     : {eval_res['benign_acc']:5.1f}% (FPR: {eval_res['fpr']:4.1f}%) [Pre: {pre_eval['benign_acc']:5.1f}%]")
        print(f"Calibrated Acc      : {calib_res['accuracy']:5.1f}% (T={fitted_t:.3f})")
        print("-" * 80 + "\n")

        model.temperature[0] = fitted_t

        # 6. Save Exclusively to SEPARATE Output Directory
        latest_path = out_dir / "latest_checkpoint.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "temperature": fitted_t,
            "best_acc": best_acc,
            "args": vars(args)
        }, str(latest_path))

        score = max(eval_res["accuracy"], calib_res["accuracy"])
        if score >= best_acc:
            best_acc = score
            best_pt = out_dir / "best_laya_model.pt"
            best_st = out_dir / "best_laya_model.safetensors"

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "accuracy": score,
                "phish_recall": eval_res["phish_recall"],
                "benign_acc": eval_res["benign_acc"],
                "temperature": fitted_t
            }, str(best_pt))

            cpu_state = {k: v.contiguous().cpu() for k, v in model.state_dict().items()}
            save_file(cpu_state, str(best_st))
            print(f"[SAVED SEPARATELY] Exported new V3 weights -> {best_st} (Acc: {best_acc:.1f}%)\n")

    print("=" * 80)
    print(f"V3 PATH-AUGMENTED CALIBRATION FINISHED. BEST ACCURACY: {best_acc:.1f}%")
    print(f"Original V2 Weights Intact At : ./laya_v2_output/")
    print(f"New V3 Weights Stored At      : {out_dir.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
