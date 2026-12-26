# Low-Level Architecture & Tensor Mechanics of Laya (System 1 Decision Engine)

> **Document Type:** Low-Level Systems & Tensor-By-Tensor Neural Architecture  
> **Source Verification:** Extracted directly from official production files: `rl_common.py`, `rl_agent_api.py`, and `rl_agent_config.json` in `NandhaKishorM/laya` (v0.3.20).  
> **Target Scope:** How to approach, modify, and fine-tune Laya for Phishing URL detection.

---

## Table of Contents
1. [Language & Script Coverage: Exactly What is Supported?](#1-language--script-coverage-exactly-what-is-supported)
2. [End-to-End Tensor Dimensions & Dataflow](#2-end-to-end-tensor-dimensions--dataflow)
3. [Component 1: The Bidirectional Encoder Backbones](#3-component-1-the-bidirectional-encoder-backbones)
4. [Component 2: Sequence Assembly & Option Marker Injection](#4-component-2-sequence-assembly--option-marker-injection)
5. [Component 3: The 2-Layer Transformer Decision Head](#5-component-3-the-2-layer-transformer-decision-head)
6. [Component 4: Option Gathering & The Scorer Sub-Network](#6-component-4-option-gathering--the-scorer-sub-network)
7. [Mathematical Loss: Strictly Proper Scoring Rule (RLCD)](#7-mathematical-loss-strictly-proper-scoring-rule-rlcd)
8. [Concrete Approach: How to Fine-Tune Laya on Your URLs](#8-concrete-approach-how-to-fine-tune-laya-on-your-urls)

---

## 1. Language & Script Coverage: Exactly What is Supported?

### The Exact Numbers
The multilingual model (`convaiinnovations/laya-multilingual`) uses the **`jhu-clsp/mmBERT-base`** encoder backbone:

* **Total Pre-trained Languages:** **1,833 languages** (trained across 3+ trillion tokens at Johns Hopkins University CLSP).
* **High-Resource Benchmark Set:** **100+ languages** supported in production routing (with **51 languages** having rigorous academic benchmarks in the official repo).
* **Tokenizer Vocabulary:** **256,000 subword tokens** (stored in a 34 MB `tokenizer.json` file).
* **Script Support:** Natively supports **25 distinct Unicode script ranges**:
  `greek`, `cyrillic`, `armenian`, `hebrew`, `arabic`, `devanagari`, `bengali`, `gurmukhi`, `gujarati`, `oriya`, `tamil`, `telugu`, `kannada`, `malayalam`, `sinhala`, `thai`, `lao`, `tibetan`, `myanmar`, `georgian`, `ethiopic`, `khmer`, `hangul`, `kana`, `han`.

### Why This Matters for Phishing
Attackers frequently use **Internationalized Domain Names (IDNs)** and mixed-script homoglyphs (e.g., swapping Latin `a` with Cyrillic `а` or Greek `α`). Because `laya-multilingual` has native tokens for all 25 script families, it preserves the exact mathematical representations of these characters rather than breaking them into unknown `[UNK]` tokens.

---

## 2. End-to-End Tensor Dimensions & Dataflow

Let:
* $B$ = Batch size (number of URL questions evaluated simultaneously)
* $L$ = Padded sequence length ($\le 512$ for English, $\le 1024$ for Multilingual)
* $d$ = Encoder hidden dimension ($d = 1024$ for ModernBERT-large, $d = 768$ for mmBERT-base)
* $K$ = Number of candidate options ($K=2$ for binary `["legitimate", "phishing"]`)

```
Input URL String (State) + Question ("Is this URL legitimate or phishing?")
                          |
                          v
         [ Tokenizer & build_sequence() ]
                          |
                          +---> input_ids:       torch.Tensor (B, L)
                          +---> attention_mask:  torch.Tensor (B, L)
                          +---> marker_pos:      torch.Tensor (B, K)  [Token indices of options]
                          +---> marker_mask:     torch.Tensor (B, K)  [Boolean valid mask]
                          +---> qtype:           torch.Tensor (B)     [0=choice, 1=score, 2=noul]
                          |
                          v
        [ Backbone Encoder (ModernBERT / mmBERT) ]
                          |
                          v
              h_enc: torch.Tensor (B, L, d)
                          |
                          v
           h = h_enc + type_emb(qtype) [Broadcast (B, 1, d)]
                          |
                          v
        [ 2-Layer TransformerEncoder (Norm-First) ]
                          |
                          v
              h_head: torch.Tensor (B, L, d)
                          |
                          v
        [ torch.gather(h_head, 1, marker_pos) ]
                          |
                          v
              m: torch.Tensor (B, K, d) [Embeddings of candidate options]
                          |
                          v
      [ Scorer MLP: LayerNorm -> Linear -> GELU -> Linear(d, 1) ]
                          |
                          v
             logits: torch.Tensor (B, K)
                          |
                          v
             p = softmax(logits / T, dim=-1)
                          |
                          v
      Probabilities: {'legitimate': 0.08, 'phishing': 0.92}
```

---

## 3. Component 1: The Bidirectional Encoder Backbones

From `rl_common.py:build_model()`:
* **English:** `answerdotai/ModernBERT-large`
  * 28 Transformer layers.
  * Hidden size $d = 1024$, Feed-Forward dim = $4096$.
  * 16 Attention heads ($d / 64$).
  * Scaled Dot-Product Attention (`attn_implementation="sdpa"`) with unpadded sequence packing.
* **Multilingual:** `jhu-clsp/mmBERT-base`
  * 22 Transformer layers.
  * Hidden size $d = 768$, Feed-Forward dim = $3072$.
  * 12 Attention heads ($d / 64$).
  * Rotary Position Embeddings (RoPE) supporting context scaling up to **8,192 tokens**.

```python
# Exact instantiation in rl_common.py
enc = AutoModel.from_pretrained(cfg["encoder"], attn_implementation="sdpa")
```

---

## 4. Component 2: Sequence Assembly & Option Marker Injection

Laya does **not** evaluate options as separate prompts. It packs the state, question, and candidate options into a single unified token sequence:

```
[CLS] <Input URL String> [SEP] <Question Instructions> Option 1: [MASK] Option 2: [MASK] [SEP] [PAD] ...
```

From `rl_common.py:build_sequence()`:
1. The URL string is tokenized and allocated to the **State Budget**:
   $$\text{State Budget} = \text{max\_len} - \text{head\_max\_len} = 512 - 192 = 320 \text{ tokens}$$
2. The options (`"legitimate"` and `"phishing"`) are formatted into the **Option Budget** (`head_max_len = 192 tokens`).
3. Each option is assigned an explicit token index position in `marker_pos`.
   * For binary phishing classification ($K=2$):
     `marker_pos = [idx_legitimate, idx_phishing]` (e.g., `[42, 47]`).

---

## 5. Component 3: The 2-Layer Transformer Decision Head

From `rl_common.py:DecisionModel`:

```python
d = encoder.config.hidden_size
nhead = max(1, d // 64)

# Norm-First Transformer Encoder Layer
layer = nn.TransformerEncoderLayer(
    d_model=d,
    nhead=nhead,
    dim_feedforward=4 * d,
    dropout=0.1,
    batch_first=True,
    norm_first=True   # Pre-Layer Normalization
)
self.head = nn.TransformerEncoder(layer, num_layers=head_layers) # head_layers = 2
self.type_emb = nn.Embedding(num_embeddings=3, embedding_dim=d)  # 0=choice, 1=score, 2=noul
```

### Forward Pass Inside the Head:
1. **Type Embedding Addition:**
   $$h_0 = h_{\text{encoder}} + \mathbf{E}_{\text{type}}[\text{qtype}]$$
   A $d$-dimensional learned vector representing the task type (`choice`) is added to all token representations in the sequence.
2. **2-Layer Self-Attention Propagation:**
   For $l \in \{1, 2\}$:
   $$\tilde{h}_{l-1} = \text{LayerNorm}(h_{l-1})$$
   $$h_l' = h_{l-1} + \text{MultiHeadAttention}(\tilde{h}_{l-1}, \tilde{h}_{l-1}, \tilde{h}_{l-1}, \text{mask}=\text{pad\_mask})$$
   $$h_l = h_l' + \text{FFN}(\text{LayerNorm}(h_l'))$$
   where $\text{FFN}(x) = \text{GELU}(x \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2$.

---

## 6. Component 4: Option Gathering & The Scorer Sub-Network

This is the exact mathematical core where decisions are formed without autoregression:

### Step 1: Marker Gathering via `torch.gather`
Instead of using a `[CLS]` token pooler, Laya extracts the exact hidden states of the option markers from `h`:

```python
# marker_pos shape: (B, K) -> expanded to (B, K, d)
idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
m = torch.gather(h, dim=1, index=idx)  # Output shape: (B, K, d)
```
* Matrix $\mathbf{m} \in \mathbb{R}^{B \times K \times d}$ contains the contextual representations of Option 1 (`legitimate`) and Option 2 (`phishing`).

### Step 2: The Scorer MLP
Each option vector $\mathbf{m}_k \in \mathbb{R}^d$ is passed through a shared Multi-Layer Perceptron:

```python
self.scorer = nn.Sequential(
    nn.LayerNorm(d),
    nn.Linear(d, d),
    nn.GELU(),
    nn.Linear(d, 1)
)
```

$$\mathbf{s}_k = \text{LayerNorm}(\mathbf{m}_k)$$
$$\mathbf{u}_k = \text{GELU}(\mathbf{s}_k \mathbf{W}_{\text{proj}} + \mathbf{b}_{\text{proj}}) \quad (\mathbf{W}_{\text{proj}} \in \mathbb{R}^{d \times d})$$
$$z_k = \mathbf{u}_k \mathbf{W}_{\text{out}} + b_{\text{out}} \quad (\mathbf{W}_{\text{out}} \in \mathbb{R}^{d \times 1}, z_k \in \mathbb{R})$$

### Step 3: Logit Masking & Softmax
```python
logits = self.scorer(m).squeeze(-1).float()     # Shape: (B, K)
logits = logits.masked_fill(~marker_mask, -1e4) # Mask unused option slots
```

The probability of option $k$ is:
$$P(k) = \frac{\exp(z_k / T)}{\sum_{j=1}^K \exp(z_j / T)}$$
where $T = 1.9064$ (for binary choice).

---

## 7. Mathematical Loss: Strictly Proper Scoring Rule (RLCD)

From `rl_common.py:proper_reward()`:
During training, Laya optimizes an objective defined by **strictly proper scoring rules**:

$$\mathcal{R}(\mathbf{p}, \mathbf{y}^*) = R_{\text{log}}(\mathbf{p}, \mathbf{y}^*) + w_{\text{sph}} R_{\text{sph}}(\mathbf{p}, \mathbf{y}^*)$$

Where:
1. **Logarithmic Score:**
   $$R_{\text{log}}(\mathbf{p}, \mathbf{y}^*) = \sum_{k=1}^K y_k^* \log(p_k + \epsilon)$$
2. **Spherical Score:**
   $$R_{\text{sph}}(\mathbf{p}, \mathbf{y}^*) = \frac{\mathbf{y}^* \cdot \mathbf{p}}{\|\mathbf{p}\|_2}$$
   *(with $w_{\text{sph}} = 0.5$)*.

Under proper scoring rules, the mathematical expectation $\mathbb{E}_{y^*}[\mathcal{R}]$ is strictly maximized if and only if:
$$\mathbf{p} = \mathbf{q}_{\text{true}}$$
This mathematically penalizes overconfident guesses on ambiguous URLs.

---

## 8. Concrete Approach: How to Fine-Tune Laya on Your URLs

To fine-tune Laya inside Lightning AI, you do **not** touch the complex inference wrapper; you directly optimize `DecisionModel`:

```python
import torch
import lightning as L
from transformers import AutoTokenizer
from laya.rl_common import build_model, proper_reward, build_sequence, collate_items

class LayaURLTrainer(L.LightningModule):
    def __init__(self, model_dir="A:/New folder (2)/laya_model", lr=2e-5):
        super().__init__()
        import json
        with open(f"{model_dir}/rl_agent_config.json") as f:
            self.cfg = json.load(f)
        self.tok = AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer")
        self.model = build_model(self.cfg, encoder_dir=f"{model_dir}/encoder")
        
        # Load pre-trained weights
        from safetensors.torch import load_file
        self.model.load_state_dict(load_file(f"{model_dir}/model.safetensors"), strict=True)
        self.lr = lr

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        return self.model(input_ids, attention_mask, marker_pos, marker_mask, qtype)

    def training_step(self, batch, batch_idx):
        logits, _ = self(
            batch["input_ids"],
            batch["attention_mask"],
            batch["marker_pos"],
            batch["marker_mask"],
            batch["qtype"]
        )
        probs = torch.softmax(logits, dim=-1)
        # Target: one-hot vector [1.0, 0.0] for benign, [0.0, 1.0] for phishing
        targets = batch["targets"] 
        
        # Proper reward calculation
        rewards = proper_reward(probs, targets, batch["qtype"], batch["marker_mask"])
        loss = -rewards.mean() # Minimize negative reward
        
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
```

### Summary of What Makes This Approach Work:
1. **Raw URL Input:** URLs enter `build_sequence()` directly without parsing or token counts.
2. **Shared Sequence Attention:** The 2-layer decision head allows the marker tokens `[MASK]` to attend directly to every character of the URL string.
3. **Calibrated Decision:** Training with `proper_reward` adjusts ModernBERT's attention weights so that ambiguous URLs produce honest ~0.50 probabilities, while true phishing URLs produce high confidence (>0.90).
