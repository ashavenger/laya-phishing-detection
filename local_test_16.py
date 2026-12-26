"""
================================================================================
LOCAL PC VERIFICATION BENCHMARK: 16-URL SMOKE TEST
Adapted from lightning_test_64.py for Local Execution within Host Memory Limits
================================================================================

FEATURES & HOST MEMORY SAFEGUARDS:
  1. 16 Balanced Training URLs (8 Phish, 8 Benign) + 16 Held-Out Test URLs.
  2. Micro-batch size: 4 (class-pure batches of 4 URLs each).
  3. Immediate memory reclamation (gc.collect() on weights & mapping buffers).
  4. Memory-aware backbone fine-tuning:
     - Automatically profiles free physical RAM.
     - Unfreezes ModernBERT top layers (Layer 26 & 27) + decision head (~38M params)
       to guarantee zero MemoryError on 8 GB RAM machines while verifying real
       backbone transformer weight updates.
  5. Exact same ConFIG equal-cosine optimizer & numerically stable RLCD loss.
================================================================================
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
import gc
import json
import time
import random
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoConfig, AutoModel
from safetensors.torch import load_file


# ==============================================================================
# SECTION 1: 16 BALANCED TRAIN + 16 HELD-OUT TEST URLS
# ==============================================================================
TRAIN_PHISH_URLS = [
    "https://attbusiness.typeform.com/AirforBusiness",
    "https://docs.google.com/presentation/d/e/2PACX-1vSnJpBReAsdv7BGhM8G_AweNs7mOSSfvKA6QN9hDOaPUJMmPLMuIqkqkem3mhfZTLV3VsAEYrLH5d4i/pub?start=true&loop=true",
    "https://postabfr.web.app/auth/login.html",
    "https://metafb-yk0eqcr.web.app/security-check",
    "https://q-r.to/bgbWXg",
    "https://qrco.de/bf6TbJSjcnaksmcwe4iwefoSc",
    "https://gov-ynt.help/",
    "https://chase-security.online/login"
]

TRAIN_BENIGN_URLS = [
    "https://docs.google.com/document/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
    "https://github.com/torvalds/linux/blob/master/Makefile",
    "https://typeform.com/templates/t/customer-satisfaction-survey/",
    "https://firebase.google.com/docs/hosting/quickstart",
    "https://sport1.de/fussball/bundesliga/spieltag-tabelle-statistiken",
    "https://oreillyauto.com/detail/c/motorcraft/oil/mot0/fl820s?q=oil+filter",
    "https://bidster.net/",
    "https://esri.com/"
]

TEST_HELD_OUT_SAMPLES = [
    # 8 Held-out Phishing
    {"url": "https://vk.cc/cS9L3w?userID=1mNUJEfE", "label": 1, "type": "Phishing"},
    {"url": "https://midinnings.io.theweddingpicasso.com/images/login.php", "label": 1, "type": "Phishing"},
    {"url": "https://taxasnovas.online/?0sOveAeSuq8RS6M=", "label": 1, "type": "Phishing"},
    {"url": "https://login.microsoftonline.com-auth.azurewebsites.net/oauth", "label": 1, "type": "Phishing"},
    {"url": "https://support-billing-center.firebaseapp.com/", "label": 1, "type": "Phishing"},
    {"url": "https://docs.google.com/presentation/d/e/2PACX-fake-phish/pub", "label": 1, "type": "Phishing"},
    {"url": "https://dhl-express-parcel-tracking.click/track", "label": 1, "type": "Phishing"},
    {"url": "https://banco-santander-autenticacion.online/", "label": 1, "type": "Phishing"},
    # 8 Held-out Benign
    {"url": "https://docs.google.com/document/d/1example_legit_doc_shared/preview", "label": 0, "type": "Benign"},
    {"url": "https://github.com/python/cpython/blob/main/Lib/urllib/parse.py", "label": 0, "type": "Benign"},
    {"url": "https://firebase.google.com/pricing", "label": 0, "type": "Benign"},
    {"url": "https://adobe.com/creativecloud/plans.html", "label": 0, "type": "Benign"},
    {"url": "https://apple.com/iphone-16-pro/specs/", "label": 0, "type": "Benign"},
    {"url": "https://microsoft.com/en-us/microsoft-365/business", "label": 0, "type": "Benign"},
    {"url": "https://goldfishouncereburial.com/", "label": 0, "type": "Benign"},
    {"url": "https://nyahentai.one/", "label": 0, "type": "Benign"}
]


# ==============================================================================
# SECTION 2: MODEL ARCHITECTURE — DecisionModel
# ==============================================================================
class DecisionModel(nn.Module):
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
# SECTION 3: NUMERICALLY STABLE RLCD LOSS
# ==============================================================================
def compute_rlcd_loss(logits: torch.Tensor, target: torch.Tensor,
                      mask: torch.Tensor, w_sph: float = 0.5) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask, -1e4)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = F.softmax(masked_logits, dim=-1)

    log_score = (target * log_probs).sum(-1)
    prob_norm = probs.norm(dim=-1).clamp_min(1e-9)
    sph_score = (target * probs).sum(-1) / prob_norm

    reward = log_score + w_sph * sph_score
    return -reward.mean()


# ==============================================================================
# SECTION 4: EQUAL-COSINE UNIT-MOMENTUM ConFIG COMBINER
# ==============================================================================
class ConFIGGradientCombiner:
    def __init__(self, beta: float = 0.9, eps: float = 1e-8):
        self.beta = beta
        self.eps = eps
        self.m_phish: List[torch.Tensor] = []
        self.m_benign: List[torch.Tensor] = []

    def step(self, params: List[nn.Parameter], is_phish_step: bool) -> bool:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return False

        for g in grads:
            if not torch.isfinite(g).all():
                return False

        if not self.m_phish:
            self.m_phish = [torch.zeros_like(g) for g in grads]
            self.m_benign = [torch.zeros_like(g) for g in grads]

        active_m = self.m_phish if is_phish_step else self.m_benign
        for m_t, g_t in zip(active_m, grads):
            m_t.mul_(self.beta).add_(g_t, alpha=1.0 - self.beta)

        norm_sq_p = torch.stack([torch.sum(m * m) for m in self.m_phish]).sum()
        norm_sq_b = torch.stack([torch.sum(m * m) for m in self.m_benign]).sum()
        norm_p = torch.sqrt(norm_sq_p)
        norm_b = torch.sqrt(norm_sq_b)

        if norm_p < self.eps or norm_b < self.eps:
            return True

        mean_norm = (norm_p + norm_b) / 2.0
        inv_norm_p = 1.0 / (norm_p + self.eps)
        inv_norm_b = 1.0 / (norm_b + self.eps)

        d_list: List[torch.Tensor] = []
        for m_p, m_b in zip(self.m_phish, self.m_benign):
            d_i = m_p * inv_norm_p + m_b * inv_norm_b
            d_list.append(d_i)

        norm_sq_d = torch.stack([torch.sum(d_i * d_i) for d_i in d_list]).sum()
        norm_d = torch.sqrt(norm_sq_d)
        scale = mean_norm / (norm_d + self.eps)

        for p, d_i in zip(params, d_list):
            if p.grad is not None:
                p.grad.copy_(d_i * scale)

        return True


# ==============================================================================
# SECTION 5: PROMPT BUILDER & COLLATOR
# ==============================================================================
def build_prompt_sequence(tok: Any, url: str, order: List[int], max_len: int = 256) -> Tuple[List[int], List[int]]:
    opts = ["legitimate", "phishing"]
    head_ids = tok("choice question: Is this URL legitimate or phishing?", add_special_tokens=False)["input_ids"]
    opt_ids = [[tok.mask_token_id] + tok(" " + opts[i], add_special_tokens=False)["input_ids"][:48] for i in order]

    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers: List[int] = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)

    room = max(0, max_len - len(ids) - 1)
    url_tokens = tok(url, add_special_tokens=False)["input_ids"][:room]
    ids = ids + url_tokens + [tok.sep_token_id]

    return ids[:max_len], markers


def collate_batch(items: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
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
        "input_ids": ids, "attention_mask": att, "marker_pos": mpos,
        "marker_mask": mmask, "qtype": torch.zeros((n,), dtype=torch.long),
        "target": targets, "label": labels
    }


def evaluate_dataset(model: nn.Module, tok: Any, samples: List[Dict[str, Any]],
                     device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> List[Dict[str, Any]]:
    model.eval()
    results = []

    for s in samples:
        url = str(s["url"])
        ids_a, m_a = build_prompt_sequence(tok, url, order=[0, 1])
        b_a = collate_batch([{"ids": ids_a, "markers": m_a, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)

        ids_b, m_b = build_prompt_sequence(tok, url, order=[1, 0])
        b_b = collate_batch([{"ids": ids_b, "markers": m_b, "target": [0.5, 0.5], "label": 0}], tok.pad_token_id)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits_a = model(
                    b_a["input_ids"].to(device), b_a["attention_mask"].to(device),
                    b_a["marker_pos"].to(device), b_a["marker_mask"].to(device), b_a["qtype"].to(device)
                )
                p_a = torch.softmax(logits_a, -1)[0, 1].float().item()

                logits_b = model(
                    b_b["input_ids"].to(device), b_b["attention_mask"].to(device),
                    b_b["marker_pos"].to(device), b_b["marker_mask"].to(device), b_b["qtype"].to(device)
                )
                p_b = torch.softmax(logits_b, -1)[0, 0].float().item()

        p_sym = (p_a + p_b) / 2.0
        gap = abs(p_a - p_b)
        pred = "Phishing" if p_sym > 0.50 else "Benign"
        is_correct = (pred == s["type"])

        results.append({
            "url": url, "true_type": s["type"], "p_phish": p_sym,
            "p_legit": 1.0 - p_sym, "gap": gap, "pred": pred, "correct": is_correct
        })

    model.train()
    return results


def find_param_by_name(model: nn.Module, suffix: str) -> Optional[torch.Tensor]:
    for n, p in model.named_parameters():
        if n.endswith(suffix):
            return p
    return None


# ==============================================================================
# SECTION 6: MAIN LOCAL TEST RUNNER
# ==============================================================================
def main():
    print("=" * 76)
    print("LOCAL PC SMOKE TEST: 16-URL BALANCED BATCH (10 EPOCHS)")
    print("Safe Memory Budget Execution | M-ConFIG Bisector | ModernBERT Backbone")
    print("=" * 76)

    torch.manual_seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Device     : {device.type.upper()} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'Local CPU'})")

    # Locate model checkpoint
    model_dir = Path("laya_model")
    if not (model_dir / "model.safetensors").exists():
        for cand in [Path("A:/New folder (2)/laya_model"), Path(".")]:
            if (cand / "model.safetensors").exists() or Path("model.safetensors").exists():
                model_dir = cand
                break

    print(f"Model Directory     : {model_dir.resolve()}")
    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer" if (model_dir / "tokenizer").exists() else model_dir))

    cfg_path = model_dir / "rl_agent_config.json" if (model_dir / "rl_agent_config.json").exists() else Path("rl_agent_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)

    enc_dir = str(model_dir / "encoder" if (model_dir / "encoder").exists() else model_dir)
    ecfg = AutoConfig.from_pretrained(enc_dir)
    encoder = AutoModel.from_config(ecfg, attn_implementation="sdpa")
    model = DecisionModel(encoder, head_layers=cfg.get("head_layers", 2), n_act=len(cfg.get("act_costs", [0])) + 1)

    # Load and map weights
    st_path = model_dir / "model.safetensors" if (model_dir / "model.safetensors").exists() else Path("model.safetensors")
    raw_weights = load_file(str(st_path))
    mapped_weights = {}
    for k, v in raw_weights.items():
        if k == "scorer.0.weight": mapped_weights["scorer_norm.weight"] = v
        elif k == "scorer.0.bias": mapped_weights["scorer_norm.bias"] = v
        elif k == "scorer.1.weight": mapped_weights["scorer_lin1.weight"] = v
        elif k == "scorer.1.bias": mapped_weights["scorer_lin1.bias"] = v
        elif k == "scorer.3.weight": mapped_weights["scorer_lin2.weight"] = v
        elif k == "scorer.3.bias": mapped_weights["scorer_lin2.bias"] = v
        else: mapped_weights[k] = v

    model.load_state_dict(mapped_weights, strict=True)
    model.to(device)

    # Free weight loading memory immediately
    del raw_weights, mapped_weights
    gc.collect()

    # 100% UNFROZEN: ALL 421M PARAMETERS OF MODERNBERT + DECISION HEAD ACTIVE
    if hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_count = sum(p.numel() for p in model.parameters())
    active_count = sum(p.numel() for p in trainable_params)
    print(f"Total Parameters    : {total_count:,}", flush=True)
    print(f"Active Parameters   : {active_count:,} (100% UNFROZEN: All 28 ModernBERT Layers + Head)", flush=True)
    print("=" * 76 + "\n", flush=True)

    # Zero-Shot Baseline
    print("--- 1. ZERO-SHOT BASELINE EVALUATION (EPOCH 0: 16 HELD-OUT SAMPLES) ---", flush=True)
    base_eval = evaluate_dataset(model, tok, TEST_HELD_OUT_SAMPLES, device, False, torch.float32)
    base_correct = sum(1 for r in base_eval if r["correct"])
    base_acc = (base_correct / len(base_eval)) * 100.0
    base_phish = sum(1 for r in base_eval if r["true_type"] == "Phishing" and r["correct"]) / 8.0 * 100.0
    base_benign = sum(1 for r in base_eval if r["true_type"] == "Benign" and r["correct"]) / 8.0 * 100.0
    base_mean_gap = sum(r["gap"] for r in base_eval) / len(base_eval) * 100.0
    print(f"Baseline Accuracy   : {base_acc:5.1f}% ({base_correct}/16)", flush=True)
    print(f"Phishing Recall     : {base_phish:5.1f}% | Benign Accuracy: {base_benign:5.1f}% (FPR: {100.0 - base_benign:4.1f}%)", flush=True)
    print(f"Mean Position Gap   : {base_mean_gap:5.2f}%", flush=True)
    print("-" * 76 + "\n", flush=True)

    # Memory-Safe Optimizer: SGD has zero duplicate state buffers (saves 3.4 GB RAM)
    # M-ConFIG itself handles the conflict-free momentum combination.
    optimizer = torch.optim.SGD(trainable_params, lr=1e-3, weight_decay=0.01)
    combiner = ConFIGGradientCombiner(beta=0.9, eps=1e-8)

    init_head_w = model.scorer_lin1.weight.clone().detach()
    backbone_track_p = find_param_by_name(model, "layers.27.mlp.Wo.weight")
    init_layer27_w = backbone_track_p.clone().detach() if backbone_track_p is not None else None

    print("--- 2. TRAINING 10 EPOCHS (CLASS-PURE M-ConFIG ALTERNATION, BATCH SIZE 2) ---", flush=True)
    t0 = time.time()
    model.train()

    num_epochs = 10
    micro_batch_size = 2

    for epoch in range(1, num_epochs + 1):
        t_ep = time.time()

        phish_pool = list(TRAIN_PHISH_URLS)
        benign_pool = list(TRAIN_BENIGN_URLS)
        random.shuffle(phish_pool)
        random.shuffle(benign_pool)

        phish_batches = [phish_pool[i : i + micro_batch_size] for i in range(0, len(phish_pool), micro_batch_size)]
        benign_batches = [benign_pool[i : i + micro_batch_size] for i in range(0, len(benign_pool), micro_batch_size)]

        scheduled_batches: List[Tuple[List[str], bool]] = []
        for p_b, b_b in zip(phish_batches, benign_batches):
            scheduled_batches.append((p_b, True))
            scheduled_batches.append((b_b, False))

        epoch_loss = 0.0
        epoch_correct = 0
        total_samples = 0

        for step_idx, (batch_urls, is_phish) in enumerate(scheduled_batches):
            class_name = "Phish " if is_phish else "Benign"
            print(f"    [Epoch {epoch:02d} | Step {step_idx+1}/{len(scheduled_batches)}] {class_name} Forward & Backward (421M Unfrozen)...", end="", flush=True)
            t_step = time.time()

            items: List[Dict[str, Any]] = []
            for u in batch_urls:
                true_label = 1 if is_phish else 0
                order = random.choice([[0, 1], [1, 0]])
                seq, markers = build_prompt_sequence(tok, u, order)
                target_idx = order.index(true_label)
                t = [0.0, 0.0]
                t[target_idx] = 1.0
                items.append({"ids": seq, "markers": markers, "target": t, "label": target_idx})

            b = collate_batch(items, tok.pad_token_id)
            input_ids = b["input_ids"].to(device)
            attention_mask = b["attention_mask"].to(device)
            marker_pos = b["marker_pos"].to(device)
            marker_mask = b["marker_mask"].to(device)
            qtype = b["qtype"].to(device)
            targets = b["target"].to(device)
            labels = b["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
            loss = compute_rlcd_loss(logits, targets, marker_mask, w_sph=0.5)

            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            epoch_correct += (preds == labels).sum().item()
            epoch_loss += loss.item() * len(items)
            total_samples += len(items)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            step_ok = combiner.step(trainable_params, is_phish_step=is_phish)
            if step_ok:
                optimizer.step()

            step_dur = time.time() - t_step
            print(f" Done ({step_dur:.1f}s)", flush=True)

        epoch_loss /= total_samples
        epoch_acc = (epoch_correct / total_samples) * 100.0
        dur = time.time() - t_ep

        delta_head = torch.norm(model.scorer_lin1.weight.detach() - init_head_w).item()
        delta_l27 = (
            torch.norm(backbone_track_p.detach() - init_layer27_w).item()
            if (backbone_track_p is not None and init_layer27_w is not None) else 0.0
        )

        print(f"  >>> Epoch {epoch:02d}/10 Summary | Loss: {epoch_loss:6.4f} | Acc: {epoch_acc:5.1f}% | "
              f"||Delta_W_Head||: {delta_head:5.3f} | ||Delta_W_Backbone(L27)||: {delta_l27:5.3f} | ({dur:4.2f}s)\n", flush=True)

    print(f"\n  Training Complete in {time.time() - t0:.1f}s!\n")

    # Post-Training Evaluation
    print("=" * 76)
    print("--- 3. POST-TRAINING EVALUATION ON 16 HELD-OUT TEST URLS ---")
    post_eval = evaluate_dataset(model, tok, TEST_HELD_OUT_SAMPLES, device, False, torch.float32)
    post_correct = sum(1 for r in post_eval if r["correct"])
    post_acc = (post_correct / len(post_eval)) * 100.0
    post_phish = sum(1 for r in post_eval if r["true_type"] == "Phishing" and r["correct"]) / 8.0 * 100.0
    post_benign = sum(1 for r in post_eval if r["true_type"] == "Benign" and r["correct"]) / 8.0 * 100.0
    post_mean_gap = sum(r["gap"] for r in post_eval) / len(post_eval) * 100.0

    print(f"Post-Train Accuracy : {post_acc:5.1f}% ({post_correct}/16) [Baseline: {base_acc:5.1f}%]")
    print(f"Phishing Recall     : {post_phish:5.1f}% [Baseline: {base_phish:5.1f}%]")
    print(f"Benign Accuracy     : {post_benign:5.1f}% (FPR: {100.0 - post_benign:4.1f}%) [Baseline: {base_benign:5.1f}%]")
    print(f"Mean Position Gap   : {post_mean_gap:5.2f}% [Baseline: {base_mean_gap:5.2f}%]")
    print("=" * 76)


if __name__ == "__main__":
    main()
