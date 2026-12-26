# Future Engineering & Training Plans: Laya Decision Engine

## 1. Context & Problem Formulation

### 1.1 Current Model State (Post-Epoch 5)
* **Overall Accuracy:** 96.2%
* **Phishing Recall:** 92.4%
* **Benign Accuracy (Bare Root Domains):** 100.0% (0.0% False Positive Rate)
* **Domain Generalization (Bare-Host Accuracy):** 89.8%
* **Calibrated Temperature:** $T = 3.208$
* **Position Bias:** 0.03% (Complete Permutation Invariance)

### 1.2 Root Cause of Path-Specific False Positives
In the head-to-head evaluation, the model correctly identified root domains (`google.com`, `allegro.pl`, `microsoft.com`) as **BENIGN (89%–95%)** and active phishing lures as **PHISHING (98%–99.9%)**. However, legitimate URLs with sensitive paths (`github.com/login` and `aws.amazon.com/console/`) received elevated phishing scores.

**Data Audit Finding:**
* **Benign Training Set (Tranco Top 1M):** 200,056 out of 200,056 URLs (**100%**) were bare root domains (`https://domain.com/`).
* **Phishing Training Set (URLhaus / PhishTank):** 53,595 out of 53,595 URLs (**100%**) had deep paths containing sensitive keyword triggers (`/login.php`, `/auth`, `/verify-account`, `/web/authen.php`).

**Spurious Correlation:**  
The neural network learned a shortcut:
$$\text{Bare Domain} \implies \text{BENIGN} \quad \Big| \quad \text{Path with } \texttt{/login} \text{ or } \texttt{/console} \implies \text{PHISHING}$$

---

## 2. Option 1: Benign Path Augmentation (The Permanent Solution)

### 2.1 Core Strategy
Break the spurious correlation by ensuring the model sees legitimate websites with complex paths, sensitive authentication portals, and enterprise console routes.

### 2.2 Taxonomy of Augmented Paths
During batch generation, clean benign domains from Tranco will be dynamically augmented using a curated distribution of legitimate web path templates:

1. **Authentication & Identity Portals (High Priority):**
   * `/login`, `/signin`, `/auth`, `/account`, `/v2/oauth`, `/sso`, `/auth/realms/master/protocol/openid-connect`
2. **Enterprise & Cloud Consoles:**
   * `/console`, `/dashboard`, `/admin/login`, `/app`, `/workspace`, `/portal`
3. **Product & Content Navigation:**
   * `/pricing`, `/docs/api/reference`, `/about-us`, `/careers`, `/blog/engineering/v1`, `/terms-of-service`
4. **E-Commerce & Account Operations:**
   * `/checkout`, `/cart`, `/orders/tracking`, `/my-account/settings`, `/billing`

### 2.3 Implementation Architecture
Two complementary approaches:

#### A. Dynamic Batch-Time Augmentation (In-Memory)
In the dataset collator (`collate_mixed_batch`), with probability $p = 0.5$, append a random legitimate path template to benign domains.
* **Advantage:** Infinite variety without inflating disk storage.
* **Preservation:** The remaining $50\%$ of benign URLs remain bare domains to preserve the model's 100% bare-domain specificity.

#### B. Static Curated Parquet Generation
Expand `data/processed/english_train.parquet` with real crawled paths from Common Crawl or Tranco domain sitemaps (e.g. 50,000 verified benign deep URLs).

---

## 3. Training & Convergence Strategy (Post-Augmentation)

### 3.1 Warm-Start Fine-Tuning
Instead of training from scratch, resume from the current checkpoint:
* **Initial Weights:** Load `best_laya_model.safetensors` (which already possesses strong ModernBERT semantic domain representations and zero position bias).
* **Optimizer Configuration:**
  * Encoder LR: $1.0 \times 10^{-5}$ (reduced to prevent representation drift)
  * Head LR: $5.0 \times 10^{-5}$
  * Schedule: 3 Epochs with Cosine Annealing
* **Expected Outcome:**
  * Phishing Recall: Maintained at $\ge 92.0\%$
  * Benign Accuracy on Bare Domains: $\ge 99.5\%$
  * Benign Accuracy on Auth Paths (`github.com/login`, `aws.amazon.com/console/`): Recovers to $\ge 95.0\%$

---

## 4. Extended Engineering Milestones

### 4.1 Milestone 2: Hard-Negative Phishing Mining
* Ingest lookalike domains that mimic brands on new gTLDs (e.g., `paypal-security-alert.live`, `google-drive-share.xyz`) to challenge the domain attention heads.

### 4.2 Milestone 3: Multilingual Generalization
* Expand the pipeline to non-English phishing attacks (Spanish, German, Japanese, Cyrillic IDN homograph attacks) using the multilingual weights branch.

### 4.3 Milestone 4: Production Serving & Latency Optimization
* Export `best_laya_model` to ONNX and TensorRT with dynamic sequence lengths.
* Target: Sub-10ms P99 inference latency on single GPU / Sub-30ms on CPU.

---

*Document Status: Draft for discussion.*
