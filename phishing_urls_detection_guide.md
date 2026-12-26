# Complete Technical Breakdown: Advanced Learning for Phishing URLs Detection to Secure Consumer-Centric Applications

> **Paper Reference:**  
> Pradeep Kumar Roy, Abhinav Kumar, and Ashish Singh, *"Advanced Learning for Phishing URLs Detection to Secure Consumer-Centric Applications,"* **IEEE Transactions on Consumer Electronics**, Vol. 70, No. 3, August 2024.  
> **DOI:** `10.1109/TCE.2024.3404459`  
> **Affiliations:** IIIT Surat, MNNIT Allahabad, KIIT Bhubaneswar, India.

---

## Table of Contents
1. [Executive Summary & Core Objectives](#1-executive-summary--core-objectives)
2. [Background & Threat Landscape in Healthcare](#2-background--threat-landscape-in-healthcare)
3. [Research Questions & Paper Contributions](#3-research-questions--paper-contributions)
4. [Mathematical Formulation of the Problem](#4-mathematical-formulation-of-the-problem)
5. [Dataset Architecture & Preprocessing Pipeline](#5-dataset-architecture--preprocessing-pipeline)
6. [Feature Engineering Taxonomy (Types 1, 2, 3 & TF-IDF)](#6-feature-engineering-taxonomy-types-1-2-3--tf-idf)
7. [Machine Learning Classifiers & Mathematical Foundations](#7-machine-learning-classifiers--mathematical-foundations)
   - [Decision Tree (Entropy & Information Gain)](#decision-tree)
   - [Logistic Regression (Sigmoid & Maximum Likelihood)](#logistic-regression)
   - [Random Forest (Bootstrapping, Random Subspaces & Voting)](#random-forest)
8. [Deep Learning Architecture: Convolutional Neural Network (CNN)](#8-deep-learning-architecture-convolutional-neural-network-cnn)
   - [Text Embedding Layer](#embedding-layer)
   - [Convolutions on Character/Word Sequences](#convolution-operation-arithmetic)
   - [Pooling Mechanisms & Dimension Reduction](#pooling-layers)
   - [Dense Layers, Loss Function & Optimizers](#dense-layers--training-regime)
9. [Experimental Setup & Evaluation Metrics](#9-experimental-setup--evaluation-metrics)
10. [Comprehensive Results & Performance Analysis](#10-comprehensive-results--performance-analysis)
    - [Evaluation Across Feature Subsets (Table II)](#feature-subset-evaluations)
    - [Feature Importance Analysis (Figures 3, 4, 5)](#feature-importance-analysis)
    - [CNN Depth Scaling (Table III: 1-Layer vs 2-Layer vs 3-Layer)](#cnn-depth-scaling)
    - [Why Random Forest Outperformed CNN](#why-random-forest-outperformed-cnn)
11. [Limitations & Future Scope](#11-limitations--future-scope)
12. [Summary Cheat Sheet for Interviews & Quick Review](#12-summary-cheat-sheet-for-interviews--quick-review)

---

## 1. Executive Summary & Core Objectives

Phishing is a social-engineering cyberattack where malicious actors clone legitimate platforms to lure users into revealing sensitive credentials, financial records, or installing malware. 

This paper develops a machine learning and deep learning framework to detect malicious/phishing URLs in real time, specifically targeting the **healthcare sector and consumer-centric applications**.

### Key Highlights:
- **Dataset Size:** 420,464 preprocessed URLs (75,643 Phishing, 344,821 Non-Phishing).
- **Core Strategy:** Comprehensive URL feature extraction (Structural lengths, character distributions, binary flags, and lexical TF-IDF) paired with ML and CNN models.
- **Top Result:** The **Random Forest (RF)** classifier trained on combined Manual Features + TF-IDF achieved **99.00% accuracy** (Precision: 0.99, Recall: 1.00, F1-Score: 1.00 for phishing URLs).
- **Deep Learning Benchmark:** A 3-layer Convolutional Neural Network (CNN) achieved 89% recall, demonstrating that handcrafted lexical/URL domain features in tree ensembles outperform pure text CNNs for this task.

```
+-----------------------------------------------------------------------------------+
|                                 System Pipeline                                   |
+-----------------------------------------------------------------------------------+
|  Raw URL  -->  Parsing & Cleaning  -->  Feature Extraction  -->  ML / CNN Model  |
|                                         - Type 1 (Lengths)       - Decision Tree  |
|                                         - Type 2 (Char Counts)   - Logistic Reg.  |
|                                         - Type 3 (IP/Shortener)  - Random Forest  |
|                                         - Lexical TF-IDF         - CNN (1-3 Layers)|
|                                                                       |           |
|                                                                       v           |
|                                                          [ Phishing vs Legitimate]|
+-----------------------------------------------------------------------------------+
```

---

## 2. Background & Threat Landscape in Healthcare

### Why Focus on Healthcare?
Healthcare organizations possess massive volumes of high-value confidential assets:
- Protected Health Information (PHI), medical history, diagnoses, and prescriptions.
- Identity and financial records: Social Security Numbers (SSN), credit card details, passports, and insurance credentials.

### Consequences of Breaches:
1. **Medical Record Tampering:** Attackers altering prescriptions or treatment plans, directly risking patient lives.
2. **Operational Disruption:** Ransomware locking hospitals, forcing surgery cancellations and emergency diversions.
3. **Black Market Value:** Medical records fetch higher prices on the dark web than standard credit card dumps because medical identity theft takes months or years to detect.

### Root Causes of Healthcare Vulnerability:
- **Legacy Infrastructure:** Hospitals still run unsupported, unmaintained systems (e.g., Windows Server 2003 / 2008) prone to remote exploits.
- **Exposed Remote Endpoints:** Misconfigured Remote Desktop Protocol (RDP) and Virtual Desktops opened up during telemedicine surges.
- **Weak Authentication:** Weak passwords, lack of mandatory Multi-Factor Authentication (MFA), and vulnerable remote access gateways.
- **The Human Element:** Medical professionals are busy and prioritize patient care over inspecting email links, making them prime targets for spear phishing.
- **COVID-19 Catalyst:** According to the SANS cyber threat report cited in the paper, **94% of healthcare organizations reported cyberattacks**.

---

## 3. Research Questions & Paper Contributions

### Research Questions Addressed:
1. *Why is the healthcare industry targeted by cybercriminals?*
2. *How did the healthcare sector become so vulnerable?*
3. *What are the specific vulnerabilities, and how can they be avoided?*
4. *What security measures can improve confidentiality and safeguard medical cloud records?*

### Major Contributions:
1. **Intelligent Security Architecture:** A real-time incoming URL classification framework designed to act as an inline shield for consumer-facing and healthcare applications.
2. **Multi-Faceted URL Feature Engineering:** Extraction and categorization of URL-level properties (domain characteristics, path lengths, special characters, token distributions) without requiring page fetching or rendering.
3. **Massive-Scale Empirical Evaluation:** Validation across **>420,000 URLs**, establishing benchmark comparisons between classical ML (Decision Trees, Logistic Regression, Random Forest) and Deep Learning (1, 2, and 3-layer CNNs).

---

## 4. Mathematical Formulation of the Problem

Let a URL $U$ be represented as an ordered sequence of $n$ characters:
$$U = \{c_1, c_2, c_3, \dots, c_n\}$$

From each URL $U_i$, a set of $m$ numerical and categorical features is extracted:
$$\mathbf{f}(U_i) = \{f_1, f_2, f_3, \dots, f_m\} \in \mathbb{R}^m$$

Let $C$ denote the set of target binary classes:
$$C = \{Ph, nPh\}$$
where:
- $Ph$: Phishing URL (malicious)
- $nPh$: Non-Phishing URL (legitimate)

The classification objective is to learn a decision mapping function $h: \mathbb{R}^m \to C$ such that for any incoming URL $U_i$, the system accurately predicts:
$$\hat{y}_i = h(\mathbf{f}(U_i)) \in \{Ph, nPh\}$$

---

## 5. Dataset Architecture & Preprocessing Pipeline

### Dataset Composition
The benchmark dataset consists of **420,464 preprocessed URL samples**:
- **Phishing Samples ($Ph$):** 75,643 (~18.0%)
- **Non-Phishing Samples ($nPh$):** 344,821 (~82.0%)
- **Train/Test Split:** 3:1 ratio (75% training = 315,348 samples, 25% testing = 105,116 samples).

> **Class Imbalance Realism:** In the real world, phishing emails represent a fraction of total email traffic. The ~1:4.5 ratio closely mimics actual traffic without excessive artificial downsampling.

### URL Preprocessing Steps
URLs are short strings (often only 15–20 characters), making meaningful feature representation challenging:
1. **URL Component Parsing:** Deconstructing the URL into RFC standards:
   - *Scheme* (`http`, `https`)
   - *Domain / Hostname* (`login.bank.com`)
   - *Top-Level Domain (TLD)* (`.com`, `.xyz`)
   - *Path* (`/secure/update`)
   - *Query String* (`?user=123&session=abc`)
   - *Fragment Identifier* (`#login`)
2. **Noise Reduction & Normalization:** Stripping default ports (`:80`, `:443`), redundant tracking tags, and harmless query fragments that do not change page destinations.
3. **Character Handling:** Special characters (`@`, `_`, `?`, `%`, `-`) are preserved because in phishing, they represent obfuscation tactics (e.g., using `@` to redirect, or hex `%20` encoding).
4. **Tokenization:** Segmenting strings by delimiters (`/`, `?`, `=`, `.`) into lexical tokens for TF-IDF vectorization.

---

## 6. Feature Engineering Taxonomy (Types 1, 2, 3 & TF-IDF)

The paper structures features into three manual categories plus automated NLP vectors:

```
                          Feature Hierarchy
                                  |
    +-------------------+---------+-----------+---------------------+
    |                   |                     |                     |
  Type 1              Type 2                Type 3                TF-IDF
(Structural /       (Character &          (Binary             (N-gram Token
 Length Metrics)     Token Frequencies)    Security Flags)     Frequencies)
```

### Table I: Complete Feature Breakdown & Cybersecurity Rationale

| Feature Category | Feature Name | Description / Extraction Method | Phishing Threat Rationale |
| :--- | :--- | :--- | :--- |
| **Type 1: Length Features** | `Length of URL` | Total character count via `len(URL)` | Phishers create long URLs to hide malicious domain names or embed target URLs within query strings. |
| | `Length of Hostname` | Number of characters in the hostname | Attackers generate long, confusing hostnames (e.g., `paypal-security-verification-portal.com`) to mimic legitimate domains. |
| | `Length of Path` | Length of the subpath string | Deeply nested paths are used to conceal suspicious script destinations. |
| | `Length of High-Level Domain (TLD)` | Character count of the TLD | Unusual long or cheap TLDs (e.g., `.accountant`, `.international`) are frequently abused. |
| **Type 2: Lexical & Character Counts** | `Number of '-'` | Count of hyphens in URL | Hyphens rarely appear in legitimate main brands (`google.com`), but abound in phishing (`paypal-login-verify.com`). |
| | `Number of '@'` | Count of `@` symbols | The `@` symbol ignores everything preceding it in browser address bars, redirecting users to whatever follows. |
| | `Number of '?'` | Count of `?` symbols | Indicates query parameters used to pass hijacked user variables or tokens. |
| | `Number of '%'` | Count of `%` symbols | Indicates URL hexadecimal encoding, frequently used to obscure malicious payloads and evade keyword filters. |
| | `Number of '.'` | Count of periods/dots | Excessive subdomains (e.g., `www.paypal.com.verification.attacker.ru`) create multi-level spoofing. |
| | `Number of '='` | Count of `=` symbols | Indicates dynamic parameters passed into PHP/ASP phishing scripts. |
| | `Number of 'http'` | Count of `http` substring | Phishers often embed `http` in the path or subdomain to make users think it's a secure link. |
| | `Number of 'https'` | Count of `https` substring | False sense of security; phishers register free SSL certs (Let's Encrypt) or embed `https` in subpaths. |
| | `Number of 'letters'` | Total alphabetical characters | Helps compute character-to-symbol ratios and detect entropy anomalies. |
| | `Number of 'www'` | Count of `www` substrings | Duplicated `www` (e.g., `www.google.com-www.phish.com`) tricks careless readers. |
| | `Number of Digits` | Count of numbers `[0-9]` | High digit counts correlate with algorithmically generated domains (DGA) and IP spoofing. |
| **Type 3: Binary Identity Flags** | `Use of IP or not` | Binary flag (1 if URL uses raw IP, 0 otherwise) | Legitimate websites almost never use raw IPv4/IPv6 addresses (`http://192.168.1.1/login`). Used by phishers to bypass domain registration checks. |
| | `Use of Shortening URL or not` | Binary flag (1 if shortened e.g., Bitly, TinyURL) | URL shorteners conceal the true destination, frequently employed in mobile SMS/email phishing. |
| **Automated NLP** | `TF-IDF Features` | Term Frequency-Inverse Document Frequency over URL tokens | Automatically captures specific deceptive keywords (e.g., `verify`, `secure`, `update`, `banking`, `login`) across the corpus. |

---

## 7. Machine Learning Classifiers & Mathematical Foundations

### Decision Tree

A non-parametric recursive partitioning algorithm that builds a tree by maximizing Information Gain.

#### 1. Entropy:
Entropy measures the impurity of a dataset $S$ containing samples from $c$ classes:
$$E(S) = - \sum_{i=1}^{c} p_i \log_2(p_i)$$
- When all samples belong to one class (pure): $E(S) = 0$.
- When classes are equally distributed (maximum disorder): $E(S) = 1$ (for binary classification).

#### 2. Information Gain:
The reduction in entropy achieved by partitioning $S$ on feature $A$:
$$IG(S, A) = E(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} E(S_v)$$
where $S_v$ is the subset of $S$ where feature $A$ takes value $v$. The algorithm selects the feature that maximizes $IG(S, A)$ at each split until terminal criteria (e.g., maximum depth, leaf size) are met.

---

### Logistic Regression

A linear model for binary classification that passes a linear combination of inputs through the logistic (Sigmoid) function to produce probabilities in $(0, 1)$.

#### 1. Hypothesis Function:
$$p(y = 1 | \mathbf{x}) = \frac{1}{1 + e^{-z}}$$
where $z$ is the linear dot product:
$$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_k x_k = \boldsymbol{\beta}^T \mathbf{x}$$

#### 2. Likelihood Function & Optimization:
Under the assumption of independently distributed Bernoulli observations, the likelihood function $L(\boldsymbol{\beta})$ is:
$$L(\boldsymbol{\beta}) = \prod_{i=1}^n \left[ p(y_i = 1 | \mathbf{x}_i; \boldsymbol{\beta}) \right]^{y_i} \cdot \left[ 1 - p(y_i = 1 | \mathbf{x}_i; \boldsymbol{\beta}) \right]^{1 - y_i}$$

Maximizing log-likelihood yields the optimal weight vector $\boldsymbol{\beta}$, typically solved via iterative gradient methods (L-BFGS, SGD).

---

### Random Forest

An ensemble bagging (Bootstrap Aggregation) technique that constructs a forest of uncorrelated decision trees.

#### 1. Bootstrap Sampling:
Given a training set of size $n$, $T$ bootstrap samples of size $n$ are drawn with replacement. The probability of any given sample $x_i$ being selected at least once is:
$$P(x_i \in \text{sample}) = 1 - \left(1 - \frac{1}{n}\right)^n$$
As $n \to \infty$, this converges to:
$$1 - e^{-1} \approx 63.2\%$$
The remaining ~36.8% of unused samples serve as the Out-Of-Bag (OOB) validation set.

#### 2. Random Feature Subspace:
At each node split, only a random subset $m \ll M$ of features (typically $\sqrt{M}$) is considered. This de-correlates individual trees, ensuring that a few dominant features do not make all trees identical.

#### 3. Majority Voting:
Predictions across all $T$ trees are aggregated:
$$\hat{y} = \operatorname{argmax}_j \sum_{t=1}^T \mathbb{I}\left(y^{(t)} = j\right)$$
where $\mathbb{I}(\cdot)$ is the indicator function ($1$ if true, $0$ otherwise).

---

## 8. Deep Learning Architecture: Convolutional Neural Network (CNN)

The authors evaluate a text-based 1D Convolutional Neural Network for end-to-end phishing prediction directly from URL tokens/characters without manual feature engineering.

```
+-----------------------------------------------------------------------------------------+
|                                  CNN Architecture Flow                                  |
+-----------------------------------------------------------------------------------------+
| URL String --> [Embedding Layer] --> [Conv1D + Kernel] --> [Pooling] --> [Dense Layer]  |
|                 Matrix S: (n x d)     Feature Maps         Downsampled    ReLU / Dense  |
|                                                                                 |       |
|                                                                                 v       |
|                                                                       [Sigmoid Output]  |
|                                                                        Prob(Phishing)   |
+-----------------------------------------------------------------------------------------+
```

### Embedding Layer
Transforms sequence tokens into continuous dense vectors.
- Let sequence length be $n$ words/tokens and embedding dimension be $d$.
- Produces a sentence/URL matrix $\mathbf{S} \in \mathbb{R}^{n \times d}$.

---

### Convolution Operation Arithmetic

Let $\mathbf{S}$ be a matrix of dimension $n=4, d=4$:
$$\mathbf{S} = \begin{bmatrix}
wv_{11} & wv_{21} & wv_{31} & wv_{41} \\
wv_{12} & wv_{22} & wv_{32} & wv_{42} \\
wv_{13} & wv_{23} & wv_{33} & wv_{43} \\
wv_{14} & wv_{24} & wv_{34} & wv_{44}
\end{bmatrix}$$

Using a bi-gram kernel $\mathbf{k}$ of size $2 \times d$ (i.e., height $h=2$, width $d=4$):
$$\mathbf{k} = \begin{bmatrix}
k_{11} & k_{21} \\
k_{12} & k_{22} \\
k_{13} & k_{23} \\
k_{14} & k_{24}
\end{bmatrix}^T = \begin{bmatrix}
k_{11} & k_{12} & k_{13} & k_{14} \\
k_{21} & k_{22} & k_{23} & k_{24}
\end{bmatrix}$$

The number of output feature map entries produced with stride 1 without padding is:
$$(n - h) + 1 = (4 - 2) + 1 = 3 \text{ features } (f_1, f_2, f_3)$$

#### Explicit Step-by-Step Feature Calculations:
1. **Window 1 (Tokens 1 & 2):**
   $$f_1 = \sum_{j=1}^4 (wv_{1j} \cdot k_{1j} + wv_{2j} \cdot k_{2j})$$
2. **Window 2 (Tokens 2 & 3):**
   $$f_2 = \sum_{j=1}^4 (wv_{2j} \cdot k_{1j} + wv_{3j} \cdot k_{2j})$$
3. **Window 3 (Tokens 3 & 4):**
   $$f_3 = \sum_{j=1}^4 (wv_{3j} \cdot k_{1j} + wv_{4j} \cdot k_{2j})$$

---

### Pooling Layers
Pooling compresses feature maps, retains translation invariance, and discards noise.

#### Average Pooling:
Over a window of size $w_s = 5$:
$$f_i = \operatorname{avg}(f_1, f_2, f_3, f_4, f_5) = \frac{1}{5} \sum_{j=1}^5 f_j$$
*Example given in paper:* For values $\{3, 4, 2, 7, 4\}$, the pooled value is $\frac{3+4+2+7+4}{5} = 4.0$.

#### Output Dimensions Formula:
If a feature map has length $|k'|$ and pooling window size is $w_s$:
$$N = \left\lfloor \frac{|k'|}{w_s} \right\rfloor$$
*Example given in paper:* If $|k'| = 50$ and $w_s = 4$, then $N = \lfloor 50 / 4 \rfloor = 12$ pooled features.

---

### Dense Layers & Training Regime
- **Hidden Layers:** Fully connected layers activated by **ReLU** or **Leaky ReLU**.
- **Output Layer:** Single neuron with **Sigmoid** activation producing $\hat{y} \in [0, 1]$.
- **Loss Function:** Binary Cross-Entropy:
  $$\mathcal{L} = - \frac{1}{M} \sum_{i=1}^M \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
- **Optimizer:** **Adam** (Adaptive Moment Estimation) optimizer.

---

## 9. Experimental Setup & Evaluation Metrics

### Computational Environment
- **Platform:** Google Colab.
- **Hardware Specs:** 68.40 GB Disk Space, 12.69 GB RAM.
- **Software Stack:** Python, Keras framework, TensorFlow backend.
- **Data Partitioning:** 75% Training, 25% Testing (3:1 ratio).

### Performance Metrics
Let:
- $TP$ (True Positive): Phishing URL correctly identified as Phishing.
- $TN$ (True Negative): Non-Phishing URL correctly identified as Non-Phishing.
- $FP$ (False Positive): Legitimate URL incorrectly flagged as Phishing.
- $FN$ (False Negative): Phishing URL missed and treated as Legitimate (the most dangerous failure mode in cybersecurity).

$$\text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## 10. Comprehensive Results & Performance Analysis

### Feature Subset Evaluations

#### Table II: Experimental Results Across Feature Combinations

| Features Categories | URL Class | Decision Tree (DT) | | | Logistic Regression (LR) | | | Random Forest (RF) | | |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | | **Prec** | **Rec** | **F1** | **Prec** | **Rec** | **F1** | **Prec** | **Rec** | **F1** |
| **Type 1** *(Lengths)* | *Ph* | 0.89 | 0.89 | 0.89 | 0.83 | 0.84 | 0.83 | **0.91** | **0.92** | **0.91** |
| | *nPh* | 0.75 | 0.78 | 0.77 | 0.82 | 0.80 | 0.81 | **0.88** | **0.89** | **0.89** |
| **Type 2** *(Char Counts)*| *Ph* | 0.90 | 0.92 | 0.91 | 0.94 | 0.93 | 0.94 | **0.94** | **0.96** | **0.95** |
| | *nPh* | 0.88 | 0.87 | 0.88 | 0.92 | 0.86 | 0.90 | **0.96** | **0.92** | **0.94** |
| **Type 3** *(Binary Flags)*| *Ph* | 0.78 | 0.70 | 0.74 | 0.54 | 0.60 | 0.57 | **0.78** | **0.76** | **0.77** |
| | *nPh* | 0.60 | 0.64 | 0.62 | 0.40 | 0.45 | 0.43 | **0.70** | **0.65** | **0.67** |
| **All Manual** | *Ph* | 0.96 | 0.94 | 0.95 | 0.96 | 0.92 | 0.94 | **0.96** | **0.96** | **0.96** |
| | *nPh* | 0.93 | 0.92 | 0.93 | 0.89 | 0.91 | 0.91 | **0.94** | **0.96** | **0.95** |
| **TF-IDF Alone** | *Ph* | 0.95 | 0.88 | 0.91 | 0.94 | 0.96 | 0.95 | **0.97** | **0.96** | **0.96** |
| | *nPh* | 0.90 | 0.88 | 0.89 | 0.92 | 0.91 | 0.91 | **0.95** | **0.96** | **0.96** |
| **Manual + TF-IDF** | *Ph* | **0.98** | **0.97** | **0.98** | **0.97** | **0.95** | **0.96** | **0.99** | **1.00** | **1.00** |
| *(Proposed)* | *nPh* | **0.96** | **0.95** | **0.96** | **0.96** | **0.95** | **0.95** | **1.00** | **0.99** | **0.99** |

#### Critical Insights from Table II:
1. **Type 2 > Type 1 > Type 3:** Character count frequencies (Type 2) provide significantly stronger discriminative signals than lengths alone or binary flags alone.
2. **Type 3 is insufficient on its own:** Binary flags alone yield poor F1 scores (0.43 to 0.77). Not all phishing URLs use IP addresses or shorteners, so they work only as supporting features.
3. **The Power of Feature Fusion:** When manual features are fused with TF-IDF, Random Forest reaches **Recall = 1.00 and F1 = 1.00 for Phishing**, representing **99% overall accuracy**.

---

### Feature Importance Analysis

Using **permutation importance** on Random Forest:

- **Type 1 Importance (Fig. 3):**
  1. `path_length` (Highest importance, ~0.14)
  2. `fd_length` (Length of first directory / high level domain)
  3. `hostname_length`
  4. `tld_length`
- **Type 2 Importance (Fig. 4):**
  1. `count-https` (Highest importance, ~0.19)
  2. `count-www` (~0.14)
  3. `count-http`
  4. `count-digits`, `count-letters`, `count-?`, `count-%`, `count-`, `count=`
- **Overall Combined Importance (Fig. 5):**
  The top discriminators remain `count-https` and `count-www`, closely followed by `count-http`, digit counts, and directory path lengths.

---

### CNN Depth Scaling

#### Table III: Performance Across CNN Architectures

| Architecture | Class | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **One-Layer CNN** | *Ph* | 0.93 | 0.76 | 0.84 |
| | *nPh* | 0.95 | 0.99 | 0.97 |
| | *Macro avg* | 0.94 | 0.87 | 0.90 |
| | *Weighted avg* | 0.95 | 0.95 | 0.95 |
| **Two-Layer CNN** | *Ph* | 0.88 | 0.84 | 0.86 |
| | *nPh* | 0.97 | 0.97 | 0.97 |
| | *Macro avg* | 0.92 | 0.91 | 0.91 |
| | *Weighted avg* | 0.95 | 0.95 | 0.95 |
| **Three-Layer CNN** | *Ph* | 0.94 | **0.89** | 0.81 |
| | *nPh* | 0.98 | 0.99 | 0.98 |
| | *Macro avg* | 0.96 | 0.94 | 0.95 |
| | *Weighted avg* | 0.97 | 0.97 | 0.97 |

#### Observations on CNN:
- Increasing CNN depth systematically improves phishing recall:
  - 1-layer: 76% Recall
  - 2-layer: 84% Recall (+8%)
  - 3-layer: 89% Recall (+5%)
- However, the 3-layer CNN precision/recall trade-off leads to an F1 of 0.81 for the phishing class.

---

### Why Random Forest Outperformed CNN

| Dimension | Random Forest + Manual Features | Text CNN |
| :--- | :--- | :--- |
| **Phishing Recall** | **1.00 (100%)** | 0.89 (89%) |
| **Phishing F1-Score**| **1.00** | 0.81 |
| **Input Representation**| Explicit structural + syntactic domain features | Character/token n-gram vectors |
| **URL Length Factor** | Robust. URLs are short (15–20 chars); engineered counts directly reflect anomalies | Difficult. Deep filters struggle to learn compositional grammar over extremely short sequences |
| **Computational Overhead** | Low training time, millisecond inference, runs on CPU | High GPU requirements, matrix convolutions |
| **Explainability** | High (Permutation feature importance directly available) | Black-box latent feature maps |

**Conclusion:** Classical tree ensembles with carefully engineered domain features remain superior to pure deep neural networks for lexical URL phishing classification.

---

## 11. Limitations & Future Scope

### Acknowledged Limitations:
1. **False Positives:** Complex legitimate URLs with multiple tracking parameters or subdomains may be misclassified.
2. **Evolving Evasion Tactics:** Phishers continuously alter tactics (e.g., zero-font attacks, Punycode/IDN homograph attacks, QR codes / Quishing, CAPTCHA walls).
3. **Model Degradation Over Time:** Offline models require scheduled re-training with up-to-date threat feeds to remain effective against newly registered TLDs and hosting providers.

### Future Research Directions:
- Incorporating live DNS query metadata, WHOIS domain age, and SSL certificate validity attributes.
- Exploring Lightweight Graph Neural Networks (GNN) and Transformer-based URL token embeddings.
- Continuous online learning setups to ingest real-time PhishTank and OpenPhish feeds automatically.

---

## 12. Summary Cheat Sheet for Interviews & Quick Review

- **Paper Title:** Advanced Learning for Phishing URLs Detection to Secure Consumer-Centric Applications (IEEE Trans. Consum. Electron., Aug 2024).
- **Core Problem:** Preventing phishing attacks in healthcare and consumer applications via URL analysis.
- **Dataset Size:** 420,464 URLs (75,643 Phishing, 344,821 Legitimate).
- **Features Extracted:**
  - *Type 1:* Lengths (URL, hostname, path, TLD).
  - *Type 2:* Character counts (`-`, `@`, `?`, `%`, `.`, `=`, `http`, `https`, `www`, letters, digits).
  - *Type 3:* Binary checks (IP address usage, URL shorteners).
  - *NLP:* Token-level TF-IDF.
- **Algorithms Compared:** Decision Tree (DT), Logistic Regression (LR), Random Forest (RF), and 1-3 Layer CNNs.
- **Champion Model:** **Random Forest** on Manual Features + TF-IDF with **99% accuracy**, **1.00 recall**, and **1.00 F1-score**.
- **Most Critical Features:** Count of `https`, count of `www`, `path_length`, and count of `digits`.
- **Key Takeaway:** Handcrafted domain-specific URL features paired with Random Forest outperform end-to-end Deep Learning CNNs on short-text URL detection.
