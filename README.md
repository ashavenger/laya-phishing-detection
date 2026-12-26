<div align="center">

<img src="assets/cyber_whaling_defense.jpg" alt="Laya Cybersecurity Phishing & Whaling Defense" width="76%"/>

# 🛡️ Laya: Neutralizing Shortcut Learning in Phishing URL Detection

### *Calibrated System-1 Decision Engine • ModernBERT-Large (421M) • PSL Tenant Isolation • 70/30 Token Budgeting • Cross-Order KL Equivariance • 4× NVIDIA H100 DDP*

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.4+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT--Large%20(421M)-7C3AED?style=for-the-badge&logo=huggingface&logoColor=white" alt="ModernBERT-Large"/>
  <img src="https://img.shields.io/badge/Hardware-4%C3%97%20H100%20SXM5%20BF16-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="4x H100"/>
  <img src="https://img.shields.io/badge/Telemetry-PhreshPhish%20(498K%20URLs)-0EA5E9?style=for-the-badge" alt="PhreshPhish"/>
  <img src="https://img.shields.io/badge/Tests-83%20Passing%20(pytest)-059669?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest 83 Passing"/>
  <a href="https://github.com/ashavenger/laya-phishing-detection/releases/tag/v1.0.0-weights">
    <img src="https://img.shields.io/badge/Weights_%26_Checkpoints-GitHub_Releases-10B981?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Releases"/>
  </a>
  <a href="laya_v3/term_paper.pdf">
    <img src="https://img.shields.io/badge/Paper-Term_Paper_PDF-EF4444?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Term Paper PDF"/>
  </a>
  <a href="presentations/Laya_Phishing_Detection_SOTA_Kinetic_Morph_v4.pptx">
    <img src="https://img.shields.io/badge/Slides-Kinetic_Morph_v4_PPTX-D97706?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white" alt="Kinetic Morph v4 Presentation"/>
  </a>
</p>

<p align="center">
  <a href="#-key-highlights">Key Highlights</a> •
  <a href="#-forensic-audit-of-prior-work">Forensic Audit (12 Flaws)</a> •
  <a href="#-six-stage-empirical-evolution">6-Stage Evolution</a> •
  <a href="#-system-1-architecture">System-1 Architecture</a> •
  <a href="#-calibration--conformal-risk">Calibration & Conformal</a> •
  <a href="#-adversarial-ood-probe-matrix">OOD Probes</a> •
  <a href="#-papers-decks--model-weights">Papers, Decks & Weights</a> •
  <a href="#-quickstart--reproduction">Quickstart</a>
</p>

<br/>

<img src="assets/laya_system_architecture.png" alt="Laya System-1 Architecture and Verified KPIs" width="96%"/>

<br/>
<sub><i>Deterministic System-1 candidate-scoring engine trained on 498,255 wild telemetry URLs across 4× NVIDIA H100 SXM5 GPUs without autoregressive decoding latency or URL prompt-injection vulnerability.</i></sub>

</div>

---

## 🎯 Key Highlights

| Metric / Pillar | Verified Result | Source & Engineering Mechanism |
| :--- | :--- | :--- |
| **PhreshPhish Held-Out ROC-AUC** | **`0.9956`** *(`96.50%` Acc • `0.9647` Macro-F1)* | [`output/training_summary.json`](laya_v3/output/training_summary.json) — 5,000-URL wild test sample after 1 epoch on `phreshphish/phreshphish` (498,255 URLs) |
| **4× NVIDIA H100 DDP Throughput** | **`475.57 URLs/s`** *(`17.46 min` total • `BF16`)* | [`train_ddp.py`](laya_v3/train_ddp.py) & [`modal_train_h100.py`](laya_v3/modal_train_h100.py) — Dual-order joint optimization + Symmetric KL (`λ = 0.5`) |
| **Adversarial OOD Probe Suite** | **`7 / 8` Resolved (`87.5%`)** | [`phreshphish_probe_results.json`](laya_v3/phreshphish_probe_results.json) — Clears `ServiceLogin` (`0.0037`) & `appleid` (`0.0027`), catches spoofed `.top` (`0.99999`) |
| **Disjoint Generalization (`V3 L40S`)** | **`0.9736` AUC** *(`92.85%` Acc • `0.9075` F1)* | [`evaluation_report.json`](laya_v3/evaluation_report.json) — Evaluated on 4,855 strictly unseen `eTLD+1` test URLs across 1,917 held-out domains |
| **Post-Hoc Beta Calibration** | **Test ECE `0.0649 → 0.0199`** *(`3.26×` tighter)* | [`calibration.py`](laya_v3/calibration.py) — Winner of 5-fold `GroupKFold` CV across 7 calibrators (`global`, `platt`, `quadratic`, `beta`, `qats`, `slice`, `feature`) |
| **Tier-1 / Conformal Risk Gates** | **`1.47%` FPR** (`85.54%` Cov.) / **`98.02%` Conformal** | Abstention band `[0.4996, 0.9846]` achieves `94.80%` decided accuracy; Split Conformal (`α = 0.05`) delivers `98.02%` singleton coverage |
| **Roy et al. (2024) Audit** | **`52.7×` FPR Surge Exposed** (`1.38% → 72.88%`) | [`rigorous_benchmark_results.json`](laya_v3/rigorous_benchmark_results.json) — At 1% phishing prevalence, Roy RF precision collapses to **`1.26%` PPV** |

---

## 🔍 Forensic Audit of Prior Work

A line-by-line methodology, math, and dataset audit of **Roy et al., *IEEE Transactions on Consumer Electronics* (2024)** (*"Advanced Learning for Phishing URLs Detection to Secure Consumer-Centric Applications"*, claiming 99.00% accuracy and 1.00 recall on 420,464 Kaggle URLs) uncovered **twelve structural defects** documented in [`flaw.md`](flaw.md) and reproduced empirically in [`rigorous_benchmark.py`](laya_v3/rigorous_benchmark.py).

<details>
<summary><b>📋 Click to expand all 12 audited flaws (F1–F12) & dual-split collapse tables</b></summary>

1. **`F1` — Domain Leakage (Random 75/25 Split):** URLs sharing the exact registrable domain (`eTLD+1`) scatter across train/test partitions, evaluating memorization rather than zero-day generalization.
2. **`F2` — Sparse TF-IDF Memorization Trap:** High-cardinality character/word n-grams overfit leaked campaign tokens and output zero vectors on unseen typo domains.
3. **`F3` — Historical Protocol Artifacts:** Top RF importances (`count-https ~0.19`, `count-www ~0.14`) exploit ~2017 HTTP phishing distributions despite >92.4% modern HTTPS phishing adoption.
4. **`F4` — False Novelty Claims:** Asserts URL length and basic punctuation counts (`@`, `?`, `.`, `https`) as novel 2024 contributions despite Ma et al. (2009) and Marchal et al. (2014).
5. **`F5` — Healthcare Domain Misrepresentation:** Frames hospital/patient EHR security while evaluating zero healthcare-specific URLs.
6. **`F6` — Zero Temporal Partitioning:** Omits chronological train/test splits to mask concept drift.
7. **`F7` — Weakened Deep Learning Baselines:** Compares RF only against fixed bigram 1D-CNNs with average pooling and no pre-trained subword representations.
8. **`F8` — Omission of Modern GBDTs:** Omits LightGBM, XGBoost, and CatBoost tabular baselines.
9. **`F9` — Zero Adversarial Evasion Testing:** Conducts no benign query injection (`?valid=www.google.com`) or IDN homoglyph robustness checks.
10. **`F10` — Base-Rate Fallacy & Missing FPR:** Reports headline accuracy at ~18% artificial lab prevalence without Bayes PPV analysis at realistic 0.1%–1.0% gateway rates.
11. **`F11` — Dataset Provenance Concealment:** Provides no DOI, commit hash, timestamps, or live/dead verification.
12. **`F12` — Mathematical & Typesetting Errors:** Published manuscript equations contain malformed set summations, operator typos (`f14`/`++`), and misplaced exponents.

| Metric | Roy RF (`Rand 75/25`) | Roy RF (`Disjoint Cal.`) | Char LR (`Rand 75/25`) | Char LR (`Disjoint Cal.`) |
| :--- | :---: | :---: | :---: | :---: |
| **Test Pool (`N`)** | 15,000 (from 60k) | 4,855 (1,917 unseen domains) | 15,000 (from 60k) | 4,855 (1,917 unseen domains) |
| **Accuracy** | 92.49% | 76.60% `[0.755–0.778]` | 96.28% | 82.25% `[0.812–0.833]` |
| **ROC-AUC** | 0.9147 | 0.7933 `[0.781–0.805]` | 0.9888 | 0.8906 `[0.881–0.899]` |
| **Macro-F1** | 0.8441 | 0.6065 | 0.9344 | 0.6949 |
| **False Positive Rate (FPR)** | **1.38%** (`0.01383`) | **72.88% (`52.7× surge`)** | 2.79% | **63.13%** |
| **Bayes PPV @ 1.0% Prevalence** | 31.07% | **1.26%** *(~79 false alarms / hit)* | 24.90% | **1.52%** |

</details>

<div align="center">
  <img src="assets/laya_forensic_benchmarks.png" alt="Domain-Disjoint FPR Collapse vs Six-Stage Engineering Progression" width="96%"/>
  <br/>
  <sub><i>Left: Platt-calibrated Roy RF suffers a 52.7× FPR jump (1.38% → 72.88%) under strict eTLD+1 isolation, crushing 1% prevalence precision to 1.26% vs 39.43% for Laya's Tier-1 abstention gate. Right: Six-stage evolutionary progression from S1 to S6.</i></sub>
</div>

---

## 📈 Six-Stage Empirical Evolution

Rather than reporting a single retrospective metric, this repository preserves the complete scientific trail—including every failed hypothesis and dataset shortcut uncovered along the way:

| Stage | Architecture & Script | Dataset & Scale | Verified Metrics | Diagnosed Flaw / Key Outcome |
| :---: | :--- | :--- | :--- | :--- |
| **S1** | **Roy RF + Char LR** [`rigorous_benchmark.py`](laya_v3/rigorous_benchmark.py) | 60k Random vs 4,855 Disjoint (1,917 `eTLD+1` domains) | Rand: `92.49%` Acc, `1.38%` FPR<br/>Disjoint: `76.60%` Acc, `0.7933` AUC, **`72.88%` FPR** | **`eTLD+1` memorization:** `52.7×` FPR surge under domain isolation; `1.26%` PPV at `1%` prevalence. |
| **S2** | **Pure Laya Base** (Zero-Shot ModernBERT-Large) | Balanced URL Eval Slice [`comparison_v1.md`](comparison_v1.md) | `49.20%` Acc, `98.00%` Recall,<br/>`0.40%` Benign Acc (**`99.60%` FPR**) | **Uncalibrated domain shift:** Predicts phishing on almost all deep strings; `1.83%` option-order bias. |
| **S3** | **M-ConFIG Prototypes** [`local_test_16.py`](local_test_16.py), [`lightning_test_64.py`](lightning_test_64.py), [`train_laya.py`](train_laya.py) | 16–64 URL Sanity Probes & Full Alternating Trial | Phishing Recall collapsed to **`3.6%`** | **Binary gradient cancellation:** Alternating phishing/benign batches produce opposing gradients ($\mathbf{m}_p \approx -\mathbf{m}_b$), stalling bisector updates; **pivoted to mixed-batch optimization**. |
| **S4** | **Laya V2 Mixed-Batch** [`lightning_full_train_v2.py`](lightning_full_train_v2.py) | `data/processed/english_train.parquet` (200k Tranco + 53.6k PhishTank) | `96.20%` Acc, `92.40%` Recall,<br/>`0.00%` root FPR, `0.02–0.03%` gap | **Path-presence shortcut:** 100% (200,056/200,056) Tranco benign negatives were naked roots (`has_path` AUC ~`0.86`), causing false positives on legitimate deep paths. |
| **S5** | **Laya V3 RLCD + Beta** [`train_v3.py`](laya_v3/train_v3.py) on Modal `L40S` | `english_train_v3.parquet` (485,451 URLs: 6,682 deep crawled paths across 1,169 of 2,429 domains + 396.5k CanonURL) | **`0.9736` AUC**, `92.85%` Acc, `0.9075` F1,<br/>`1.47%` Tier-1 FPR, **`5/8` OOD probes** | **`robots.txt` `Disallow:` crawl blindspot:** Sitemap/Wayback crawlers omit `/ServiceLogin` & `/sign-in`; authored [`prepare_dataset_v4.py`](laya_v3/prepare_dataset_v4.py) synthetic injection, then **deliberately rejected it** to avoid teaching to the test. |
| **S6** | **Laya PhreshPhish** [`train_ddp.py`](laya_v3/train_ddp.py) on `4× H100` DDP | `phreshphish/phreshphish` (**498,255 wild telemetry URLs**, 56 train / 21 test shards, zero synthetic) | **`0.9956` AUC, `96.50%` Acc, `0.9647` F1**,<br/>**`7/8` (`87.5%`) OOD probes**, `17.46m` (`475.57 URLs/s`) | **Path & `robots.txt` shortcuts eliminated naturally:** Clears Google/Apple logins cleanly while blocking `.top` spoof (`0.99999`), QR redirect (`0.99991`), and LAN IP (`0.98737`). |

---

## 🧠 System-1 Architecture

Causal LLM detectors (System-2) suffer $O(N)$ autoregressive decoding latency, GPU cost explosions at $10^7+$ gateway URLs/day, JSON schema drift, and **direct URL prompt injection** (`?q=Ignore_prior_rules`). **Laya** eliminates all four using a non-autoregressive bidirectional **System-1 candidate-scoring encoder**:

```mermaid
flowchart LR
    U["Raw Input URL"] --> P["1. urlprep.py<br/>WHATWG IPv4 • IDNA • PSL Lock<br/>Host <= 48 + 70/30 PQ Budget"]
    P --> T["2. Cross-Order Builder<br/>Order A: [legit, phish]<br/>Order B: [phish, legit]"]
    T --> E["3. ModernBERT-Large (421M)<br/>28L • d=1024 • RoPE • SDPA<br/>+ type_emb + 2L Pre-LN Head"]
    E --> K["4. Loss Objective<br/>S5: Spherical RLCD (M=4)<br/>S6: Dual-Order BF16 + KL (0.5)"]
    K --> C["5. Beta Calibrator + Triage<br/>ECE 0.0649 -> 0.0199<br/>Abstain [0.4996, 0.9846] / Conformal"]
```

### Core Engineering Modules
* **Deterministic Canonicalizer & 70/30 Token Budgeter ([`urlprep.py`](laya_v3/urlprep.py)):**
  * Resolves WHATWG integer (`3232235777`), hex (`0xC0A80001`), and octal IPv4 literals into dotted-quad form; compresses IPv6; encodes Unicode labels via IDNA (`xn--`); preserves **case-sensitive** path/query characters (`ServiceLogin` vs `servicelogin`); selectively normalizes printable percent-escapes excluding `%25`.
  * Enforces **Public Suffix List (PSL) private-tenant isolation** (`include_psl_private_domains=True`) so PaaS hosts (`user.github.io`, `app.web.app`) lock at tenant grain without split leakage.
  * Within the 512-token context budget (`head_max_len = 192` reserved for prompt headers/markers), allocates up to `48` protected tokens to host labels (never truncating `eTLD+1`), and splits remaining path+query budget **`70%` prefix / `30%` tail** around `[...]` elision.
* **Bidirectional Decision Head (`DecisionModel` in [`train_v3.py`](laya_v3/train_v3.py) & [`train_ddp.py`](laya_v3/train_ddp.py)):**
  * Wraps `convaiinnovations/laya` (**ModernBERT-Large**, 421M params, 28 layers, $d=1024$, $d_{\text{ff}}=4096$, 16 heads) with a learned `nn.Embedding(3, 1024)` segment embedding, a 2-layer Pre-LN `TransformerEncoder` head allowing `[MASK]` option markers to cross-attend URL subwords, and shared `LayerNorm -> Linear -> GELU -> Linear` projection.
* **Optimization Regimes:**
  * **Stage 5 (`train_v3.py`):** Soft cross-entropy + group-relative **RLCD** strictly proper spherical scoring ($w_{\text{sph}} = 0.75$, $M=4$ Gaussian perturbations $\sigma=0.3$) + Symmetric Cross-Order KL ($\lambda = 0.5$) with `BalancedBatchSampler`.
  * **Stage 6 (`train_ddp.py`):** Hardware-native `torch.bfloat16` DDP across 4× NVIDIA H100 (`Global Batch = 256`, `lr_backbone = 1.5e-5`, `lr_head = 5.0e-5`, 8% cosine warmup over 1,946 steps) optimizing Dual-Order Cross-Entropy + Symmetric Cross-Order KL ($\lambda = 0.5$) in 17.46 minutes.
* **Multilingual Companion Track (`laya-multilingual` — `mmBERT-base`, 322M, Untrained):** Early threat-feed scripts (`prepare_datasets.py`) staged malicious-only feeds (`cert_pl`, `urlhaus`, `jpcert`) into `data/processed/multilingual_*.parquet` (125,849 train rows); pairing benign IDN negatives to train `mmBERT-base` across 1,833 languages remains queued for future work.

---

## 🎯 Calibration & Conformal Risk

Post-hoc probability calibration in [`calibration.py`](laya_v3/calibration.py) & [`fit_calibration.py`](laya_v3/fit_calibration.py) runs **5-fold domain-grouped CV (`GroupKFold`)** over seven architectures (`global`, `platt`, `quadratic`, `beta`, `qats`, `slice`, `feature`) on strictly non-synthetic validation data (`english_val_v3`, 7,467 URLs) and reports on unseen `english_test_v3` (4,855 URLs, 1,917 domains):

| Operating Mode | Coverage / Review Rate | False Positive Rate | False Negative Rate | Decided Accuracy | ECE / Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated V3 (`T = 1.0`)** | 100% / 0% review | Threshold-dependent | Threshold-dependent | 92.85% (`AUC 0.9736`) | `0.0649` / `0.0670` |
| **Beta Calibrator + Abstain Band `[0.4996, 0.9846]`** | **85.54%** / `14.46%` Tier-2 | **`1.47%`** *(vs `72.88%` Roy RF)* | `5.38%` | **`94.80%`** | **`0.0199`** / **`0.0502`** |
| **Class-Conditional Split Conformal (`α = 0.05`)** | **98.02%** / `1.98%` review | `6.30%` *(empirical 93.70% leg. cov.)* | `5.36%` *(94.64% phish cov.)* | `94.31%` | Quantiles `(0.7269, 0.5025)` |

> At a **1.0% enterprise phishing base rate**, Bayes' Theorem raises operational precision from **1.26% PPV (`Roy RF`) → 39.43% PPV (`Laya V3 Tier-1 Abstain Band`)**—a **31.3× reduction in SOC alert noise**.

---

## 🛡️ Adversarial OOD Probe Matrix

Evaluating four systems across eight out-of-distribution enterprise authentication, developer, cloud, brand-spoof, QR-redirect, and private-IP URLs isolates how Stage 6 resolved V3's `robots.txt` crawler blindspot:

<div align="center">
  <img src="assets/laya_probe_matrix.png" alt="8-Probe OOD Adversarial Enterprise Comparison Matrix" width="96%"/>
</div>

* **Stage 6 (`Laya PhreshPhish 4× H100` — 7/8 = 87.5%):** Drops `accounts.google.com/ServiceLogin?service=mail` (`0.9999 → 0.0037`) and `appleid.apple.com/sign-in` (`0.9965 → 0.0027`) to near-zero while decisively flagging brand-spoofed `.top` (`0.99999`), QR redirect (`0.99991`), and RFC-1918 IP banking (`0.98737`). The sole borderline enterprise OAuth URL (`paypal.com/signin?returnUri=...`, **`0.6274`**) sits cleanly inside V3's `[0.4996, 0.9846]` Tier-2 analyst review zone rather than exceeding `0.9846`.

---

## 📚 Papers, Decks & Model Weights

This repository acts as both complete reproducible research archive and permanent artifact storage:

### Research Paper & Presentation Decks (In Git)
* **Complete Term Paper:** [`laya_v3/term_paper.pdf`](laya_v3/term_paper.pdf) (Typst source: [`laya_v3/paper.typ`](laya_v3/paper.typ) & [`laya_v3/references.bib`](laya_v3/references.bib))
* **Final Kinetic Morph Presentation:** [`presentations/Laya_Phishing_Detection_SOTA_Kinetic_Morph_v4.pptx`](presentations/Laya_Phishing_Detection_SOTA_Kinetic_Morph_v4.pptx)
* **Evolutionary Journey Deck:** [`presentations/Laya_Phishing_Detection_Journey.pptx`](presentations/Laya_Phishing_Detection_Journey.pptx)
* **Executive Reference Deck & PDF:** [`presentations/Laya_Phishing_Detection_Final.pptx`](presentations/Laya_Phishing_Detection_Final.pptx) • [`presentations/Laya_Phishing_Detection_Final.pdf`](presentations/Laya_Phishing_Detection_Final.pdf)
* **Animated Defense Overview:** [`presentations/Phishing_URL_Detection_Animated_SOTA.pptx`](presentations/Phishing_URL_Detection_Animated_SOTA.pptx)

### Best Model Checkpoints (`GitHub Release v1.0.0-weights` — Free Permanent Storage)
Because `ModernBERT-Large` checkpoints are **~1.61 GB each** (above Git's 100 MiB object cap and under GitHub Releases' 2 GiB per-asset limit), all five evolutionary stage checkpoints are preserved cleanly as direct-download Release assets under **[`v1.0.0-weights`](https://github.com/ashavenger/laya-phishing-detection/releases/tag/v1.0.0-weights)**:

| Release Asset | Stage | Size | SHA-256 Prefix | Provenance & Use Case |
| :--- | :---: | :---: | :--- | :--- |
| **`best_laya_phreshphish_h100.pt`** *(Recommended)* | **S6** | `1,606.18 MB` | `ae6ac4003f2e2cd1` | Flagship 4× H100 `BF16` checkpoint trained on 498,255 wild `PhreshPhish` URLs (`0.9956` AUC, `7/8` probes) — expected by [`demo.py`](demo.py) |
| **`best_laya_v3_model.pt`** | **S5** | `1,606.18 MB` | `47a877fca47a2884` | Modal `L40S` RLCD + Deep Crawl checkpoint (`0.9736` AUC on disjoint `english_test_v3`) paired with `evaluation_report.json` |
| **`best_laya_v2_model.pt`** | **S4** | `1,607.19 MB` | `7f960f41c5ade103` | Mixed-batch V2 checkpoint trained on Tranco + PhishTank (`laya_v2_output/best_laya_model.pt`) |
| **`best_laya_finetuned_v1.pt`** | **S4** | `1,607.19 MB` | `69a9457f10c2bceb` | Initial V2 fine-tuning run checkpoint (`laya_finetuned_output/best_laya_model.pt`) |
| **`best_laya_finetuned_v1.safetensors`** | **S4** | `1,607.13 MB` | `63eff0f785060f81` | Zero-pickle `safetensors` weight mirror (`laya_finetuned_output/best_laya_model.safetensors`) |
| **`laya_training_datasets.zip`** | **S4–S5** | `36.58 MB` | `4e400e9765cf713c` | Raw `phishtank_valid.csv` + `english_train{,_v3,_v4}.parquet` training splits *(stored in Releases so Git clones stay clean)* |

---

## 🗂️ Repository Map

<details>
<summary><b>📁 Click to inspect directory layout & module responsibilities</b></summary>

| Path | Responsibility |
| :--- | :--- |
| [`demo.py`](demo.py) | Dual-order interactive CLI inference script loading `best_laya_phreshphish_h100.pt` |
| [`laya_v3/urlprep.py`](laya_v3/urlprep.py) | Deterministic URL canonicalizer, WHATWG IPv4/IPv6/IDN parser, PSL tenant lock & 70/30 token budgeter |
| [`laya_v3/consistency_loss.py`](laya_v3/consistency_loss.py) | Symmetric Cross-Order KL loss & canonical-order flip-rate evaluators |
| [`laya_v3/train_v3.py`](laya_v3/train_v3.py) | `DecisionModel` architecture, `BalancedBatchSampler`, & spherical RLCD training loop (`L40S`) |
| [`laya_v3/train_ddp.py`](laya_v3/train_ddp.py) | Production `torchrun --nproc_per_node=4` `BF16` DDP trainer for `PhreshPhish` (`4× H100`) |
| [`laya_v3/modal_train.py`](laya_v3/modal_train.py) / [`modal_train_h100.py`](laya_v3/modal_train_h100.py) / [`modal_eval.py`](laya_v3/modal_eval.py) | Serverless GPU orchestration & column-projected HuggingFace Parquet streaming |
| [`laya_v3/calibration.py`](laya_v3/calibration.py) / [`fit_calibration.py`](laya_v3/fit_calibration.py) / [`dump_logits.py`](laya_v3/dump_logits.py) | 5-fold `GroupKFold` calibrator tournament (7 calibrators), abstention bands & split conformal quantiles |
| [`laya_v3/export_onnx.py`](laya_v3/export_onnx.py) / [`onnx_tools.py`](laya_v3/onnx_tools.py) | Dynamic-axis FP32 & QInt8 ONNX exporters + `CalibratedLayaONNX` latency harness |
| [`laya_v3/collect_benign_paths.py`](laya_v3/collect_benign_paths.py) / [`augment_dataset.py`](laya_v3/augment_dataset.py) / [`audit_shortcuts.py`](laya_v3/audit_shortcuts.py) | Sitemap/Wayback/CDX crawler (`6,682` paths / `1,169` domains), augmentation & shortcut audit |
| [`laya_v3/rigorous_benchmark.py`](laya_v3/rigorous_benchmark.py) / [`compare_roy_baseline.py`](laya_v3/compare_roy_baseline.py) / [`check_new_model_probes.py`](laya_v3/check_new_model_probes.py) | Dual-split Roy RF / Char LR / Laya statistical benchmarks, 95% bootstrap CIs & OOD probing |
| [`laya_v3/test_*.py`](laya_v3/) | 8 automated `pytest` test modules covering URL prep, crawlers, RLCD gradients, calibration & ONNX |
| [`laya_v3/paper.typ`](laya_v3/paper.typ) / [`term_paper.pdf`](laya_v3/term_paper.pdf) / [`references.bib`](laya_v3/references.bib) | Publication-ready IEEE 2-column Typst manuscript & compiled PDF |
| [`data/`](data/) & `laya_v3/*.parquet` | Validation/test splits & threat feeds (`benign_deep.parquet`, `english_{val,test}_v3.parquet`, `multilingual_*.parquet`); full training splits live in Release [`laya_training_datasets.zip`](https://github.com/ashavenger/laya-phishing-detection/releases/tag/v1.0.0-weights) |
| [`presentations/`](presentations/) & [`assets/`](assets/) | Stylized PowerPoint/PDF decks & verified dark-theme PNG architecture/benchmark graphics |
| [`flaw.md`](flaw.md), [`finetuning.md`](finetuning.md), [`comparison_v1.md`](comparison_v1.md), [`laya_architecture.md`](laya_architecture.md) | Forensic audit notes, training logs & architectural specs |

</details>

---

## ⚡ Quickstart & Reproduction

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ashavenger/laya-phishing-detection.git
cd laya-phishing-detection
pip install -r requirements.txt
```

### 2. Download Flagship `PhreshPhish` Weights (GitHub Release)
```bash
# Download the recommended Stage 6 (4x H100) checkpoint directly into laya_v3/output/
gh release download v1.0.0-weights -R ashavenger/laya-phishing-detection \
  -p "best_laya_phreshphish_h100.pt" -D laya_v3/output

# (Optional) Download Stage 4/5 training Parquets + PhishTank raw CSV + SHA256SUMS.txt
gh release download v1.0.0-weights -R ashavenger/laya-phishing-detection \
  -p "laya_training_datasets.zip" -p "SHA256SUMS.txt"
```

### 3. Run Dual-Order Live URL Inference (`demo.py`)
```bash
# Score built-in adversarial probes (requires convaiinnovations/laya encoder+tokenizer from HuggingFace)
python demo.py

# Score custom URLs
python demo.py "https://accounts.google.com/ServiceLogin" "http://paypal.com.account-verification-notice.top/login.php"
```

### 4. Run Unit Test Suite & Baseline Audit
```bash
# Core engineering test suite (83 tests across 7 modules; excludes optional ONNX latency test without onnx pkg)
pytest -q laya_v3 --ignore=laya_v3/test_latency_tools.py

# Reproduce Roy et al. (2024) dual-split Random vs. Domain-Disjoint audit
python laya_v3/rigorous_benchmark.py
```

### 5. Reproduce Distributed `4× H100` DDP Training (`Modal`)
```bash
modal run laya_v3/modal_train_h100.py
```

---

## 👥 Research Team & Attribution

**Department of Computer Science and Engineering**
*Atal Bihari Vajpayee – Indian Institute of Information Technology and Management (ABV-IIITM), Gwalior, India (2026)*

| Contributor | Role / Roll No. |
| :--- | :--- |
| **Ayush Kumar Pal** | Lead Author & Systems Architect (`2026 MIS-04`) |
| **Katroth Srikanth** | Co-Author & Research Collaborator (`2026 MIS-07`) |
| **T Harshith** | Co-Author & Research Collaborator (`2026 MIS-14`) |
| **Prof. Karm Veer Arya** | Faculty Supervisor (Professor, CSE) |

---

<div align="center">
  <sub>Built with domain-disjoint evaluation discipline • All reported metrics trace directly to verified logs in <code>laya_v3/*.json</code> and <a href="laya_v3/term_paper.pdf"><code>term_paper.pdf</code></a></sub>
</div>
