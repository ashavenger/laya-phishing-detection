"""train_ddp.py - Production 4x H100 DistributedDataParallel (DDP) Training Engine for Laya on PhreshPhish.

Runs via `torchrun --nproc_per_node=4 train_ddp.py` across 4x NVIDIA H100 (80GB SXM5).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

import consistency_loss as cl
import urlprep as up
import train_v3 as tr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LayaH100DDP")


class PhreshDataset(Dataset):
    def __init__(self, urls: List[str], labels: List[int]):
        self.urls = urls
        self.labels = labels

    def __len__(self) -> int:
        return len(self.urls)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.urls[idx], self.labels[idx]


def collate_fn_builder(tok, max_len: int = 512):
    def collate(batch):
        urls = [b[0] for b in batch]
        labels = [b[1] for b in batch]
        # Order A: [legit, phish] (0: legit, 1: phish)
        batch_a = tr.collate_order_batch(tok, urls, [0, 1], max_len=max_len)
        # Order B: [phish, legit] (0: phish, 1: legit)
        batch_b = tr.collate_order_batch(tok, urls, [1, 0], max_len=max_len)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        return batch_a, batch_b, labels_tensor
    return collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--base-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=64)  # 64 per GPU * 4 GPUs = 256 global
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-head", type=float, default=5.0e-5)
    parser.add_argument("--cons-lam", type=float, default=0.5)
    args = parser.parse_args()

    # 1. Initialize Distributed Process Group
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(minutes=30),
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    if rank == 0:
        logger.info(f"Initialized DDP cluster: {world_size} GPUs (Local Rank {local_rank})")

    # 2. Load Base Architecture Snapshot
    base_path = Path(args.base_dir)
    tok_dir = base_path / "tokenizer" if (base_path / "tokenizer").exists() else base_path
    enc_dir = base_path / "encoder" if (base_path / "encoder").exists() else base_path

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    ecfg = AutoConfig.from_pretrained(str(enc_dir))
    if hasattr(ecfg, "classifier_dropout"):
        ecfg.classifier_dropout = 0.1
    encoder = AutoModel.from_config(ecfg)
    encoder.gradient_checkpointing_enable()

    model = tr.DecisionModel(encoder, head_layers=2)

    # Load base pretrained ModernBERT weights if available
    st_file = base_path / "model.safetensors"
    if st_file.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_file))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if rank == 0:
            logger.info(f"Loaded base ModernBERT safetensors (missing={len(missing)}, unexpected={len(unexpected)})")

    model = model.to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # 3. Load Dataset
    if rank == 0:
        logger.info(f"Loading datasets: {args.train_data} and {args.test_data}")

    df_train = pd.read_parquet(args.train_data, columns=["url", "label"])
    train_urls = df_train["url"].tolist()
    train_labels = df_train["label"].to_numpy().astype(int).tolist()

    train_ds = PhreshDataset(train_urls, train_labels)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    collate = collate_fn_builder(tok, max_len=512)

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate,
        drop_last=True,
    )

    # 4. Optimizer & Scheduler
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    backbone_params_decay = [p for n, p in model.module.encoder.named_parameters() if not any(nd in n for nd in no_decay)]
    backbone_params_nodecay = [p for n, p in model.module.encoder.named_parameters() if any(nd in n for nd in no_decay)]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("module.encoder")]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params_decay, "lr": args.lr_backbone, "weight_decay": 0.01},
            {"params": backbone_params_nodecay, "lr": args.lr_backbone, "weight_decay": 0.0},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    total_steps = len(loader) * args.epochs
    warmup_steps = int(0.08 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    if rank == 0:
        logger.info(f"Total steps: {total_steps:,} | Warmup: {warmup_steps:,} | Global Batch Size: {args.batch_size * world_size}")

    # 5. Training Loop
    model.train()
    t_start = time.time()
    step = 0
    running_loss = 0.0
    urls_processed = 0

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for batch_a, batch_b, labels in loader:
            step += 1
            urls_processed += len(labels) * world_size

            t_a = {k: v.to(local_rank, non_blocking=True) for k, v in batch_a.items()}
            t_b = {k: v.to(local_rank, non_blocking=True) for k, v in batch_b.items()}
            y = labels.to(local_rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z_a = model(**t_a)  # [B, 2] order: [legit, phish]
                z_b = model(**t_b)  # [B, 2] order: [phish, legit]

                # Targets: for order A, target index is y (0: legit, 1: phish)
                loss_a = F.cross_entropy(z_a, y)
                # for order B, target index is (1 - y)
                loss_b = F.cross_entropy(z_b, 1 - y)
                base_loss = 0.5 * (loss_a + loss_b)

                # Cross-Order Consistency KL
                p_a = F.softmax(z_a, dim=-1)
                p_b = F.softmax(z_b, dim=-1)
                p_b_flipped = torch.flip(p_b, dims=[-1])
                kl_loss = 0.5 * (
                    F.kl_div(p_a.log(), p_b_flipped, reduction="batchmean") +
                    F.kl_div(p_b_flipped.log(), p_a, reduction="batchmean")
                )
                loss = base_loss + args.cons_lam * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

            if step % 50 == 0 and rank == 0:
                elapsed = time.time() - t_start
                rate = urls_processed / max(1.0, elapsed)
                avg_l = running_loss / 50.0
                running_loss = 0.0
                cur_lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch {epoch+1}/{args.epochs} | Step {step:4d}/{total_steps} ({step/total_steps*100:5.1f}%) | "
                    f"Loss: {avg_l:6.4f} | Throughput: {rate:6.1f} URLs/s | Elapsed: {elapsed/60:4.1f}m | LR: {cur_lr:8.2e}"
                )

    # Synchronize all ranks
    dist.barrier()

    # 6. Evaluation and Checkpoint Saving on Rank 0
    if rank == 0:
        total_time = time.time() - t_start
        overall_throughput = (len(train_ds) * args.epochs) / total_time
        logger.info(f"Training completed in {total_time/60:.2f} minutes ({total_time:.1f}s)!")
        logger.info(f"Average throughput across 4x H100: {overall_throughput:.1f} URLs/sec")

        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ckpt_file = out_path / "best_laya_phreshphish_h100.pt"

        # Unwrap DDP model
        state_dict = model.module.state_dict()
        torch.save(state_dict, str(ckpt_file))
        logger.info(f"Saved unwrap checkpoint ({ckpt_file.stat().st_size/1e6:.1f} MB) to {ckpt_file}")

        # Quick evaluation on sample of test split
        logger.info(f"Running validation on held-out test split: {args.test_data}")
        df_test = pd.read_parquet(args.test_data, columns=["url", "label"])
        # Evaluate 5,000 held-out samples
        df_test_sample = df_test.sample(n=min(5000, len(df_test)), random_state=42)
        test_urls = df_test_sample["url"].tolist()
        y_test = df_test_sample["label"].to_numpy().astype(int)

        model.eval()
        preds_all = []
        with torch.no_grad():
            for i in range(0, len(test_urls), 64):
                chunk = test_urls[i: i+64]
                f_a = tr.collate_order_batch(tok, chunk, [0, 1])
                t_a = {k: v.to(local_rank) for k, v in f_a.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    za = model.module(**t_a)
                pa = torch.softmax(za, dim=-1)[:, 1].float().cpu().numpy()
                preds_all.extend(pa)

        p_arr = np.array(preds_all)
        auc = roc_auc_score(y_test, p_arr)
        acc = accuracy_score(y_test, p_arr >= 0.5)
        f1 = f1_score(y_test, p_arr >= 0.5, average="macro")

        report = {
            "training_time_seconds": total_time,
            "training_time_minutes": total_time / 60.0,
            "throughput_urls_per_sec": overall_throughput,
            "total_samples": len(train_ds),
            "test_sample_auc": float(auc),
            "test_sample_accuracy": float(acc),
            "test_sample_macro_f1": float(f1),
        }
        (out_path / "training_summary.json").write_text(json.dumps(report, indent=2))
        logger.info(f"Test Sample Evaluation -> ROC-AUC: {auc:.4f} | Accuracy: {acc*100:.2f}% | Macro-F1: {f1:.4f}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
