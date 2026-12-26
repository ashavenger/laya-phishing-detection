"""test_train_v3.py - Comprehensive Unit Tests for Laya V3 Training Engine."""
import random
from typing import List

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

import consistency_loss as cl
import train_v3 as tr


class DummyEncoderConfig:
    hidden_size = 64
    num_hidden_layers = 1
    num_attention_heads = 2
    intermediate_size = 128


class DummyEncoder(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.config = DummyEncoderConfig()
        self.emb = nn.Embedding(500, d)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)
        return type("Output", (), {"last_hidden_state": h})()


class DummyTokenizer:
    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3
    mask_token = "[MASK]"

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=None, **kwargs):
        # Deterministic dummy tokenizer mapping characters to token IDs
        tokens = [ord(c) % 400 + 4 for c in text]
        if truncation and max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]
        return {"input_ids": tokens}


def test_decision_model_forward_and_shapes():
    d = 64
    encoder = DummyEncoder(d=d)
    model = tr.DecisionModel(encoder, head_layers=1)

    bs, seq_len = 4, 32
    input_ids = torch.randint(0, 400, (bs, seq_len))
    attention_mask = torch.ones((bs, seq_len), dtype=torch.long)
    marker_pos = torch.tensor([[4, 8], [5, 9], [6, 10], [7, 11]], dtype=torch.long)
    marker_mask = torch.ones((bs, 2), dtype=torch.bool)
    qtype = torch.zeros((bs,), dtype=torch.long)

    logits = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
    assert logits.shape == (bs, 2), f"Expected shape {(bs, 2)}, got {logits.shape}"
    assert not torch.isnan(logits).any()


def test_balanced_batch_sampler():
    b_urls = [f"https://benign-{i}.com/" for i in range(100)]
    p_urls = [f"https://phish-{i}.top/login" for i in range(40)]
    batch_size = 16

    sampler = tr.BalancedBatchSampler(b_urls, p_urls, batch_size=batch_size, seed=42)
    assert len(sampler) > 0

    batches = list(sampler)
    for urls, labels in batches:
        assert len(urls) == batch_size
        assert len(labels) == batch_size
        assert sum(labels) == batch_size // 2, "Expected exactly 50% phishing"
        assert labels.count(0) == batch_size // 2, "Expected exactly 50% benign"


def test_collate_order_batch():
    tok = DummyTokenizer()
    urls = ["https://example.com/login", "https://google.com/search?q=test"]
    order = [0, 1]

    batch = tr.collate_order_batch(tok, urls, order, max_len=128)
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["marker_pos"].shape == (2, 2)
    assert batch["marker_mask"].shape == (2, 2)
    assert batch["qtype"].shape == (2,)


def test_cross_order_step_and_grad_flow():
    encoder = DummyEncoder(d=64)
    model = tr.DecisionModel(encoder, head_layers=1)
    tok = DummyTokenizer()

    urls = ["https://example.com/test", "https://evil.cfd/auth"]
    labels = torch.tensor([0, 1], dtype=torch.long)

    feeds_a = tr.collate_order_batch(tok, urls, [0, 1], max_len=128)
    feeds_b = tr.collate_order_batch(tok, urls, [1, 0], max_len=128)

    z_a = model(**feeds_a)
    z_b = model(**feeds_b)

    loss, metrics = cl.cross_order_loss(z_a, z_b, labels, lam=0.5)
    assert loss.item() > 0.0
    assert "ce" in metrics
    assert "cons" in metrics

    loss.backward()

    # Verify gradients flow into both head and backbone
    assert model.scorer_lin2.weight.grad is not None
    assert encoder.emb.weight.grad is not None
    assert not torch.isnan(model.scorer_lin2.weight.grad).any()
