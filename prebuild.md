# Pre-Build Specification: Non-Autoregressive Multilingual Phishing URL Detection via Fine-Tuned Laya

> **System Paradigm:** Zero Feature Engineering | Raw URL Input | Non-Autoregressive Decision Engine  
> **Target Environment:** Lightning AI (Strict 16 GB RAM Allocation)  
> **Model Family:** Convai Innovations Laya (`laya` & `laya-multilingual`)

---

## The Four Core Architectural Pillars

### 1. Vast Multi-Source Cross-Language Dataset
* **Core Objective:** Eliminate the sampling bias and domain leakage of legacy datasets by aggregating vast, live, multi-jurisdictional repositories.
* **Malicious Ingestion Feeds:**
  * OpenPhish (Live global zero-day feed covering multi-regional phishing campaigns).
  * PhishTank (Community-validated active attacks across global targets).
  * URLhaus / abuse.ch (Active malware/phishing payloads, including Internationalized Domain Names).
* **Benign Baseline Feeds:**
  * Tranco Top 1M (Modern, manipulation-resistant global traffic list).
  * Tranco Country-Specific Lists (Regional top domains e.g., `.de`, `.jp`, `.br`, `.in`, `.fr`, `.cn`, `.ru`).
  * Cisco Umbrella 1M (Global recursive DNS resolution baseline).
* **Zero Feature Engineering Guarantee:**
  * URLs are preserved as **100% raw character strings**.
  * No manual length counting, character counts, or token parsing.
  * Train and test partitions are split strictly by registered base domain (`eTLD+1`) to prevent data leakage.

---

### 2. Leverage and Fine-Tune Open-Source Laya
* **Core Model Architecture:**
  * **English Track:** `convaiinnovations/laya` (ModernBERT-large backbone, ~421M parameters).
  * **Multilingual Track:** `convaiinnovations/laya-multilingual` (mmBERT-base backbone, ~322M parameters, 100+ languages).
* **Why Laya Over Traditional Generative LLMs:**
  * **Non-Autoregressive Decision Engine:** Evaluates inputs in a single forward pass (~33 ms latency) without token-by-token generation overhead.
  * **Structured State-Question Schema:** Takes the raw URL string as `state` and evaluates a typed `Choice` or `Noul` proposition directly.
  * **Calibrated Confidence Scoring:** Pre-trained with proper scoring rules (RLCD); fine-tuning calibrates output probabilities to minimize operational false alarms.
* **Two-Stage Performance Protocol:**
  * **Stage A (Zero-Shot Baseline):** Measure out-of-the-box accuracy on raw URLs to establish the pre-trained foundation baseline.
  * **Stage B (Domain-Adapted Fine-Tuning):** Adapt bidirectional attention layers directly to URL syntax and character sequences.

---

### 3. Execution within 16 GB RAM on Lightning AI
* **Resource Optimization Profile:**
  * Model Weights in BF16/FP16: **~0.65 GB – 0.85 GB**.
  * Working Optimizer States (AdamW 8-bit / FP16): **~1.70 GB**.
  * Activation Footprint (Batch Size 64, Sequence Length 256): **~2.50 GB**.
  * Memory-Mapped Dataset Streaming (PyArrow): **~2.00 GB**.
  * Total Peak Memory Consumption: **~8.5 GB to 9.5 GB** (Leaves >6 GB safe headroom within the 16 GB limit).
* **Lightning AI Directives:**
  * Enable mixed-precision training (`precision="16-mixed"` or `"bf16-mixed"`).
  * Stream datasets to disk/RAM using memory-mapped buffers to prevent out-of-memory crashes.
  * Use gradient accumulation (batch size 32/64 with accumulation steps of 2) to maintain flat memory ceilings.

---

### 4. Dual-Track Language Strategy (English vs. Multilingual)
* **Track 1: English-Only Benchmark:**
  * Evaluated strictly on Latin-script, English-targeted phishing campaigns using `convaiinnovations/laya`.
  * Establishes the baseline accuracy for domestic brand spoofing (e.g., PayPal, Microsoft, Chase).
* **Track 2: Cross-Language & Multilingual Benchmark:**
  * Evaluated across cross-border campaigns in 100+ languages using `convaiinnovations/laya-multilingual`.
  * Specifically targets Internationalized Domain Names (IDNs), Punycode prefixes (`xn--`), Cyrillic/Greek homoglyphs, and non-Latin regional banks.
  * Proves that cross-lingual pre-training prevents the catastrophic failure of English-only models when faced with international attacks.

---

## Operational Workflow Summary

```
+---------------------------------------------------------------------------------------+
|                                    End-to-End Workflow                                |
+---------------------------------------------------------------------------------------+
|  Step 1: Ingestion & Aggregation                                                      |
|          OpenPhish + PhishTank + URLhaus + Tranco (Global & Country Feeds)            |
|                                     |                                                 |
|                                     v                                                 |
|  Step 2: Strict Domain-Disjoint Split (Zero Leakage)                                  |
|          Split raw URLs into Train / Val / Test (Grouped by eTLD+1)                   |
|                                     |                                                 |
|                                     v                                                 |
|  Step 3: Dual-Track Evaluation on Lightning AI (16 GB RAM)                            |
|          Track 1: English Raw URLs  --> laya (421M)                                   |
|          Track 2: Global/Multi URLs --> laya-multilingual (322M)                      |
|                                     |                                                 |
|                                     v                                                 |
|  Step 4: Empirical Assessment                                                         |
|          Compare Zero-Shot Baseline vs. Fine-Tuned Domain Accuracy                    |
+---------------------------------------------------------------------------------------+
```
