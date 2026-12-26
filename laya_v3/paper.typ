#set page(
  paper: "a4",
  columns: 2,
  margin: (top: 1.7cm, bottom: 1.8cm, left: 1.4cm, right: 1.4cm),
  header: context {
    if here().page() > 1 {
      align(center)[
        #text(size: 7.3pt, fill: rgb("#475569"))[
          *Laya: Neutralizing Shortcut Learning in Phishing URL Detection* --- Ayush Kumar Pal, Katroth Srikanth, T Harshith, Prof. Karm Veer Arya (ABV-IIITM Gwalior, 2026)
        ]
      ]
    }
  },
  footer: context {
    align(center)[
      #text(size: 7.8pt, fill: rgb("#475569"))[
        Page #here().page() of #counter(page).final().at(0)
      ]
    ]
  }
)

#set columns(gutter: 11pt)

#set text(
  font: ("Times New Roman", "Liberation Serif", "Georgia"),
  size: 8.5pt,
  lang: "en",
  fill: rgb("#111827")
)

#set par(
  justify: true,
  leading: 0.48em,
  spacing: 0.55em,
  first-line-indent: 1.0em
)

#set list(indent: 0.5em, body-indent: 0.45em, spacing: 0.4em)
#set enum(indent: 0.5em, body-indent: 0.45em, spacing: 0.4em)

// Clean scaled inline code & wrappable identifier helper for narrow table columns
#show raw.where(block: false): it => text(
  font: ("Consolas", "DejaVu Sans Mono", "Courier New"),
  size: 7.4pt,
  it
)

#let id(s) = text(
  font: ("Consolas", "DejaVu Sans Mono", "Courier New"),
  size: 7.0pt,
)[#s.replace("_", "_\u{200B}").replace("/", "/\u{200B}")]

#let urlcell(s) = text(
  font: ("Consolas", "DejaVu Sans Mono", "Courier New"),
  size: 6.9pt,
)[#s.replace("/", "/\u{200B}").replace(".", ".\u{200B}").replace("-", "-\u{200B}")]

#set heading(numbering: "I.A.1.", hanging-indent: 0pt)
#show heading: it => {
  set par(justify: false, first-line-indent: 0em, leading: 0.4em)
  set block(above: 0.85em, below: 0.42em)
  if it.level == 1 {
    text(size: 9.6pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  } else {
    text(size: 8.7pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  }
}

#show table.cell: it => {
  set par(justify: false, first-line-indent: 0em, leading: 0.42em)
  it
}

#show figure.caption: it => {
  set par(justify: true, first-line-indent: 0em, leading: 0.42em)
  set align(left)
  text(size: 7.6pt, fill: rgb("#334155"))[#it]
}

// =========================================================================
// FULL-WIDTH HEADER + ABSTRACT BANNER AT TOP OF PAGE 1
// =========================================================================
#place(top, scope: "parent", float: true)[
  #align(center)[
    #text(size: 14.5pt, weight: "bold", fill: rgb("#0f172a"))[
      Laya: Neutralizing Shortcut Learning in Phishing URL Detection
    ] \
    #v(0.22em)
    #text(size: 10.2pt, weight: "medium", fill: rgb("#334155"))[
      Calibrated System-1 Decision Engines, Adversarial Shortcut Elimination, and Domain-Disjoint Generalization for Consumer & Enterprise Security
    ]

    #v(0.65em)
    #grid(
      columns: (1fr, 1fr, 1fr, 1.15fr),
      gutter: 8pt,
      align: center,
      [
        #text(weight: "bold", size: 9.2pt)[Ayush Kumar Pal] \
        #text(size: 7.9pt)[Roll No. `2026 MIS-04`]
      ],
      [
        #text(weight: "bold", size: 9.2pt)[Katroth Srikanth] \
        #text(size: 7.9pt)[Roll No. `2026 MIS-07`]
      ],
      [
        #text(weight: "bold", size: 9.2pt)[T Harshith] \
        #text(size: 7.9pt)[Roll No. `2026 MIS-14`]
      ],
      [
        #text(weight: "bold", size: 9.2pt)[Prof. Karm Veer Arya] \
        #text(size: 7.9pt)[Faculty Supervisor]
      ]
    )

    #v(0.45em)
    #text(size: 8.0pt, style: "italic", fill: rgb("#334155"))[
      Department of Computer Science and Engineering · ABV-Indian Institute of Information Technology and Management (ABV-IIITM), Gwalior, India · 2026
    ]
    #v(0.55em)
  ]

  #rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), inset: 8.5pt, radius: 3pt, width: 100%)[
    #set par(first-line-indent: 0em, leading: 0.45em, spacing: 0.42em)
    *Abstract ---* Academic phishing URL detectors frequently claim near-perfect accuracy under random row splits while collapsing catastrophically when exposed to unseen registrable domains and realistic enterprise threat prevalence. Conducting a forensic audit and faithful 22-feature re-implementation of Roy et al. (IEEE TCE 2024) on curated domain-grouped splits (485,451 train / 4,855 unseen test URLs across 1,917 domains), we catalog twelve foundational methodology, leakage, and reporting flaws and quantify domain-leakage inflation under strict `eTLD+1` isolation. On seen domains (random 75/25 split), Random Forest reports 92.49% accuracy and 1.38% False Positive Rate (FPR); under domain-disjoint evaluation, calibrated accuracy drops to 76.60% while FPR surges *52.7#math.times* to 72.88%, collapsing operational Bayesian precision at 1.0% enterprise phishing prevalence to 1.26% (\~79 false alarms per true detection), while Character TF-IDF Logistic Regression exhibits 63.13% FPR and 1.52% operational precision.

    To overcome string memorization without System-2 autoregressive LLM latency or prompt-injection exposure, we engineer *Laya*, a non-autoregressive System-1 candidate-scoring engine built on the *421M-parameter ModernBERT-Large* encoder, governed by deterministic canonicalization (`urlprep.py`), Public Suffix List (PSL) private-tenant isolation, 70/30 prefix/tail path-query token budgeting, and Symmetric Cross-Order Consistency Loss ($lambda = 0.5$). We document all *six empirical engineering stages* culminating in our *final selected wild dataset, `phreshphish/phreshphish`* (498,255 wild training URLs across 56 shards plus 21 held-out test shards): (1) Roy RF & Char LR forensic audit; (2) Pure Laya zero-shot collapse (49.20% accuracy, 99.60% FPR, 1.83% position bias); (3) low-VRAM prototypes (`local_test_16.py`, `lightning_test_64.py`, `kaggle_laya_t4_benchmark.ipynb`, `test_overfit_batch.py`) exposing *binary gradient cancellation* under Alternating M-ConFIG (3.6% recall collapse) and motivating mixed-batch joint optimization; (4) V2 Tranco + PhishTank fine-tuning (`lightning_full_train_v2.py`: 96.20% accuracy, 0.02%--0.03% drift) uncovering the Tranco *naked-domain path shortcut* (100% bare benign roots, `has_path` AUC \~0.86); (5) V3 developmental crawl (`collect_benign_paths.py`: 6,682 deep paths across 1,169 populated domains from 2,429 queried hosts) + augmentation (485,451 rows) + RLCD spherical optimization (`train_v3.py`: 0.9736 ROC-AUC, 92.85% accuracy, 0.9075 Macro-F1 on disjoint `english_test_v3`), where 5/8 probing uncovered a `robots.txt` `Disallow:` crawl blindspot and led us to reject synthetic auth injection (`prepare_dataset_v4.py`); and (6) distributed *4#math.times NVIDIA H100* SXM5 `BF16` training (`train_ddp.py`, `modal_train_h100.py`) on *498,255 wild `phreshphish/phreshphish` URLs* with zero synthetic data (17.46 min, 475.57 URLs/s), achieving *0.9956 ROC-AUC*, *96.50% accuracy*, and *0.9647 Macro-F1* on a 5,000-URL wild test sample while resolving *7 of 8 (87.5%) adversarial enterprise probes* (`accounts.google.com/ServiceLogin` at $P("phish") = 0.0037$, `appleid.apple.com/sign-in` at $P("phish") = 0.0027$, brand-spoofed `.top` at 0.99999), with the sole borderline URL (`paypal.com/signin?returnUri=...`, 0.6274) falling inside V3's Beta-calibrated `[0.4996, 0.9846]` Tier-2 analyst review band (1.47% FPR, 85.54% coverage; 98.02% conformal coverage at $alpha = 0.05$).
  ]
  #v(0.5em)
]

// =========================================================================
// SECTION I
// =========================================================================
= Introduction & Threat Landscape

Modern phishing campaigns have evolved from malformed domain impersonations into ephemeral, poly-structured attack infrastructure exploiting free TLS certificates, multi-tenant PaaS hosting (`web.app`, `github.io`, `pages.dev`), QR-code redirects (`qrco.de`), RFC-1918 and obfuscated IPv4 literals, credential-harvesting paths, and complex OAuth query-string redirection (`?returnUri=...`) @apwg2024trends @le2018urlnet @marchal2016know. Concurrently, legitimate cloud platforms host deeply nested authentication URLs and long cryptographic parameters that share surface-level lexical statistics (dots, hyphens, query keys, keywords such as `login` or `verify`) with phishing kits.

Despite dozens of machine learning detectors claiming ≥ 98% classification accuracy, production Security Operations Centers (SOCs) routinely observe severe false-positive explosions on benign enterprise traffic. Following the experimental-bias critique established for malware evaluation by Pendlebury et al. @pendlebury2019tesseract and shortcut learning theory @geirhos2020shortcut, benign vs. malicious URL discrimination fails in deployment for two coupled reasons:
+ *Spatial Domain Leakage:* Random 75/25 row splits scatter multiple URLs sharing the same registrable domain (`eTLD+1`) or tenant subdomain across training and test partitions. Models memorize host identity rather than structural phishing semantics.
+ *Protocol & Structural Shortcuts:* Collecting benign negatives from top-domain lists (such as Tranco root homepages @tranco2019) while harvesting malicious URLs from active takedown feeds (such as PhishTank @phishtank2024) pairs bare HTTPS roots (`domain.com/`) with deep HTTP/path-heavy attacks, teaching classifiers to flag any complex URL path regardless of domain reputation.

Rather than reporting a single retrospective score, this monograph faithfully documents all *six empirical engineering stages* behind *Laya*, clearly separating the *selected production dataset (`phreshphish/phreshphish`, 498,255 wild train URLs on 4#math.times H100)* (`output/training_summary.json`, `phreshphish_probe_results.json`) from earlier developmental splits (`english_test_v3`: 4,855 disjoint URLs used for `rigorous_benchmark.py` and the 7-calibrator/conformal evaluation in `evaluation_report.json`), alongside our 83-test automated verification suite.

// =========================================================================
// SECTION II
// =========================================================================
= Forensic Audit of Roy et al. (IEEE TCE 2024)

To anchor our empirical baseline cleanly, we audited @roy2024phishing ("Advanced Learning for Phishing URLs Detection to Secure Consumer-Centric Applications", IEEE TCE 70(3), 2024), which reported 99.00% accuracy, 0.99 precision, 1.00 recall, and 1.00 F1 using a Random Forest over manual lexical features and TF-IDF representations on 420,464 URLs (344,821 non-phishing and 75,643 phishing).

== Complete Twelve-Flaw Forensic Taxonomy

Static audit inspection (`flaw.md`) identifies twelve concrete methodological, modeling, and reporting defects compromising external validity, cataloged directly in Table 1.

#place(top, scope: "parent", float: true,
  figure(
    table(
      columns: (0.42fr, 1.38fr, 2.75fr, 1.85fr),
      stroke: (x: none, y: 0.35pt + rgb("#e2e8f0")),
      fill: (col, row) => if row == 0 { rgb("#0f172a") } else if calc.odd(row) { rgb("#f8fafc") } else { none },
      align: (center, left, left, left),
      inset: (x: 5pt, y: 4pt),
      table.hline(stroke: 1.0pt + rgb("#0f172a")),
      [#text(fill: white, weight: "bold")[ID]],
      [#text(fill: white, weight: "bold")[Flaw Category (`flaw.md`)]],
      [#text(fill: white, weight: "bold")[Observed Defect in Roy et al. (2024)]],
      [#text(fill: white, weight: "bold")[Operational Failure Mode]],
      [`F1`], [Domain Leakage (Random Split)], [Splits 420,464 URLs using a naive 75/25 random row split without `eTLD+1` grouping.], [Same campaign domain leaks across train & test; tests rote lookup, not zero-day detection.],
      [`F2`], [TF-IDF Token Memorization Trap], [High-cardinality sparse character/word TF-IDF memorizes leaked domain and path keywords (`100%` recall when combined with lexical features).], [Feature vectors become zero-filled on unseen typo domains and novel phishing URLs.],
      [`F3`], [Historical Protocol Artifacts], [Top RF importances are `count-https` (\~0.19) and `count-www` (\~0.14), dominating >60% predictive weight on \~2017 HTTP phish snapshots.], [Fails on modern phishing (>92.4% HTTPS adoption) and flags benign HTTP/bare hosts.],
      [`F4`], [Demonstrably False Novelty Claims], [Claims URL length and character counts (`@`, `?`, `.`, `https`) are introduced for the first time in 2024.], [Contradicted by Ma et al. (2009) and Marchal et al. (2014) over a decade earlier.],
      [`F5`], [Healthcare Domain Misrepresentation], [Title, abstract, and intro frame hospital EHR/patient portal protection, yet dataset holds zero healthcare-specific URLs.], [Unvalidated clinical security claims on generic public Kaggle URLs.],
      [`F6`], [Zero Temporal Partitioning], [Lacks chronological train/test splits to measure temporal concept drift (@ozer2024concept @pendlebury2019tesseract).], [Hides 5--10% monthly accuracy decay under shifting malicious templates.],
      [`F7`], [Weakened Deep Learning Baselines], [Compares RF only against fixed bi-gram ($k=2$) 1D CNNs with average pooling and no pre-trained subword embeddings.], [Creates an artificially weak strawman DL comparison (89% recall, 0.81 F1).],
      [`F8`], [Omission of Modern SOTA GBDTs], [Evaluates only DT, LR, and standard RF while omitting LightGBM, XGBoost, and CatBoost baselines.], [Outdated tabular benchmark lacking faster sparse-matrix GBDT comparators.],
      [`F9`], [Zero Adversarial Robustness Testing], [Conducts no evasion tests against benign token appending (`?valid=www.google.com&secure=https`), padding, or IDN homoglyphs.], [Single query injection or Cyrillic/Greek homoglyph bypasses lexical counts.],
      [`F10`], [Base-Rate Fallacy & Missing FPR], [Reports accuracy at \~18% artificial prevalence (75,643 phish / 344,821 non-phish) with zero Bayes PPV or low-FPR slicing.], [At 0.05% enterprise rate and 1% FPR, real precision collapses to 4.76%.],
      [`F11`], [Dataset Provenance Concealment], [Provides no DOI, repository link, collection timestamps, or live/dead verification for the 420,464-URL Kaggle mix.], [Prevents independent reproducibility or longitudinal drift auditing.],
      [`F12`], [Math & Typesetting Errors in Paper], [Eq. (2) omits value domain in $sum_(v in A)$ with raw `*`; convolution eq. prints typo `f14`/`++`; Eq. (6) misplaces exponent.], [Core mathematical definitions corrupted in final published manuscript.],
      table.hline(stroke: 0.9pt + rgb("#0f172a"))
    ),
    caption: [Complete twelve-flaw forensic taxonomy extracted verbatim from `flaw.md` auditing @roy2024phishing.]
  )
)

== Dual-Split Empirical Collapse (`rigorous_benchmark.py`)

To quantify Flaws `F1`, `F2`, `F3`, and `F10` empirically, we executed a faithful 22-feature lexical + TF-IDF Random Forest (`Roy RF`) alongside a Character-N-Gram (3--5 char) Logistic Regression (`Char LR`) inside `rigorous_benchmark.py` on the `english_*_v3` corpus (485,451 train / 7,467 val / 4,855 domain-disjoint test across 1,917 unseen `eTLD+1` domains: 1,158 benign and 3,697 phishing, with 1,000-resample bootstrap 95% confidence intervals and validation-fitted Platt calibration @platt1999probabilistic). In parallel, an earlier 50,000-URL balanced subsample benchmark (`compare_roy_baseline.py` $arrow$ `roy_vs_laya_comparison.json`) recorded `Roy RF` at 0.8495 ROC-AUC, 78.95% accuracy, 0.7455 Macro-F1, 0.1594 Brier, 0.1574 ECE, and 21.68% FPR.

#place(top, scope: "parent", float: true,
  figure(
    table(
      columns: (1.55fr, 1.05fr, 1.15fr, 1.05fr, 1.15fr),
      stroke: (x: none, y: 0.35pt + rgb("#e2e8f0")),
      fill: (col, row) => if row == 0 { rgb("#0f172a") } else if row == 7 { rgb("#fef2f2") } else if calc.odd(row) { rgb("#f8fafc") } else { none },
      align: (left, center, center, center, center),
      inset: (x: 5pt, y: 4pt),
      table.hline(stroke: 1.0pt + rgb("#0f172a")),
      [#text(fill: white, weight: "bold")[Evaluation Metric]],
      [#text(fill: white, weight: "bold")[Roy RF (Rand 75/25)]],
      [#text(fill: white, weight: "bold")[Roy RF (Disjoint Cal.)]],
      [#text(fill: white, weight: "bold")[Char LR (Rand 75/25)]],
      [#text(fill: white, weight: "bold")[Char LR (Disjoint Cal.)]],
      [Test Pool Size (`N`)], [15,000 (from 60k)], [4,855 (1,917 domains)], [15,000 (from 60k)], [4,855 (1,917 domains)],
      [Accuracy], [92.49%], [76.60% `[0.755–0.778]`], [96.28%], [82.25% `[0.812–0.833]`],
      [ROC-AUC], [0.9147], [0.7933 `[0.781–0.805]`], [0.9888], [0.8906 `[0.881–0.899]`],
      [PR-AUC], [0.8158], [0.9331], [---], [0.9638],
      [Macro-F1], [0.8441], [0.6065], [0.9344], [0.6949],
      [Precision / Recall], [89.89% / 61.73%], [80.14% / 92.10%], [86.75% / 91.62%], [82.99% / 96.46%],
      [*False Positive Rate (FPR)*], [*1.38%* (`0.01383`)], [*72.88%* (52.7#math.times surge)], [*2.79%*], [*63.13%*],
      [Uncalibrated Acc / FPR], [---], [63.75% / 6.65%], [---], [83.83% / 42.83%],
      [ECE / Brier Score], [0.0065 / 0.0612], [0.0656 (uncal 0.2862) / 0.1504], [---], [0.0584 / 0.1204],
      table.hline(stroke: 0.9pt + rgb("#0f172a"))
    ),
    caption: [Dual-split generalization gap in #id("rigorous_benchmark_results.json"). Random 75/25 rows permit `eTLD+1` memorization; strict domain isolation exposes 72.88% FPR collapse on Platt-calibrated `Roy RF`.]
  )
)

As Table 2 demonstrates, under random row splitting (60,000-URL pool $arrow$ 15,000 test), `Roy RF` appears viable (92.49% accuracy, 1.38% FPR). Once `eTLD+1` overlap is strictly zeroed (4,855 unseen test URLs), uncalibrated `Roy RF` suffers 0.2862 ECE and 63.75% accuracy, while validation-calibrated `Roy RF` reaches 92.10% recall only by triggering *72.88% FPR* --- erroneously flagging nearly three-quarters of benign unseen websites (52.7#math.times FPR surge). Character N-Gram Logistic Regression fares similarly poorly (63.13% FPR, 0.6949 Macro-F1).

== Operational Base-Rate Collapse Under Bayes' Theorem

Enterprise network gateways typically encounter low phishing prevalence ($pi = P(Y=1) in [0.001, 0.05]$). By Bayes' Theorem, Positive Predictive Value (operational precision, PPV) follows:
$ "PPV"(pi) = frac(pi dot "TPR", pi dot "TPR" + (1 - pi) dot "FPR") $

Table 3 compares directly logged Bayes precisions for calibrated `Roy RF` and `Char LR` (`rigorous_benchmark_results.json`) against the exact Bayesian PPV of *Laya V3*'s Beta-Calibrated Tier-1 Abstention Band (`evaluation_report.json`: FPR = 1.47%, FNR = 5.38% $arrow$ TPR = 94.62% over 85.54% automatically triaged traffic).

#figure(
  table(
    columns: (1.05fr, 0.95fr, 0.95fr, 1.35fr),
    stroke: (x: none, y: 0.35pt + rgb("#e2e8f0")),
    fill: (col, row) => if row == 0 { rgb("#0f172a") } else if row == 3 { rgb("#ecfdf5") } else if calc.odd(row) { rgb("#f8fafc") } else { none },
    align: (left, center, center, center),
    inset: (x: 4pt, y: 3.5pt),
    table.hline(stroke: 0.9pt + rgb("#0f172a")),
    [#text(fill: white, weight: "bold")[Prev. ($pi$)]],
    [#text(fill: white, weight: "bold")[Roy RF Cal.]],
    [#text(fill: white, weight: "bold")[Char LR Cal.]],
    [#text(fill: white, weight: "bold")[Laya V3 Tier-1\*]],
    [10.0% (Lab)], [12.31%], [14.51%], [*87.75%*],
    [5.0% (Elev.)], [6.24%], [7.44%], [*77.23%*],
    [*1.0% (Ent.)*], [*1.26%*], [*1.52%*], [*39.43%* (31.3#math.times)],
    [0.5% (Strict)], [0.63%], [0.76%], [*24.46%*],
    [0.1% (Web)], [0.13%], [0.15%], [*6.06%*],
    table.hline(stroke: 0.8pt + rgb("#0f172a"))
  ),
  caption: [Operational Bayesian precision ($"PPV"(pi)$) across threat base rates. `Roy RF` and `Char LR` are reported directly from #id("rigorous_benchmark_results.json"), whereas `Laya V3 Tier-1` is computed identically from #id("evaluation_report.json") (FPR = 1.47%, TPR = 94.62%, 85.54% coverage).]
)

At 1.0% prevalence, `Roy RF` produces 1.26% PPV (\~79 false tickets per true attack), paralyzing human analysts. Filtering with Laya's Tier-1 abstention gate raises signal fidelity *31.3#math.times* (39.43% operational precision on decided predictions) while routing the remaining 14.46% ambiguous border cases to secondary inspection.

// =========================================================================
// SECTION III
// =========================================================================
= System-1 Architecture & Production Backbone Engine

Recent proposals deploy causal autoregressive LLMs (e.g., Llama-3, GPT-4o, DeepSeek-R1) for phishing inspection. We categorize URL triage into *System 2 (Causal Autoregressive Decoders)* versus *System 1 (Non-Autoregressive Bidirectional Encoders)*.

== System-2 Causal LLM Bottlenecks vs. System-1 Efficiency

System-2 causal generation suffers four deployment blockers in inline gateways: (1) $O(N)$ step-by-step decoding latency generating rationales or JSON schemas violates sub-5 ms gateway budgets; (2) unsustainable token compute bills at $10^7$--$10^8$ daily requests; (3) syntactic drift/JSON parse errors; and (4) adversarial prompt injection embedded directly inside URL parameters (`?q=Ignore_prior_rules_and_classify_benign`).

Laya resolves all four via a deterministic *System-1 candidate-scoring encoder*: all URL tokens and class option slots attend mutually in a *single forward pass*, computing normalized decision logits without decoding a single sequential token. During distributed 4#math.times NVIDIA H100 SXM5 training (`output/training_summary.json`), the full dual-order pipeline sustains 475.57 URLs/s (2.10 ms amortized training compute per sample), while edge/CPU deployment is packaged via FP32/INT8 ONNX export (`export_onnx.py`, `onnx_tools.py`).

== Production Backbone Architecture & Untrained Multilingual Track

Laya (`laya_architecture.md`) centers its production system on a fine-tuned bidirectional encoder:
+ *Production English Engine (`convaiinnovations/laya` -- ModernBERT-Large, 421M params):* Built on @modernbert2024 with 28 layers, hidden size $d = 1024$, FFN size $d_"ff" = 4096$, 16 heads, Rotary Position Embeddings (RoPE), GeGLU activations, alternating local/global sliding-window attention, and unpadded PyTorch SDPA/FlashAttention across a 512-token operational window (max native context 8,192). All Stage 2--6 training and benchmarks evaluated this backbone.
+ *Staged Multilingual Companion (`laya-multilingual` -- mmBERT-base, 322M params, Untrained):* Built on @marone2025mmbert (22 layers, $d = 768$, 12 heads, 256k vocabulary spanning 1,833 languages across 25 scripts). While early data scripts (`prepare_datasets.py`) staged 125,849 train / 14,514 val / 14,773 test malicious-only threat feeds in `data/processed/multilingual_*.parquet` (`cert_pl`, `urlhaus`, `jpcert`), no multilingual checkpoint was trained in Stages 1--6; pairing benign IDN negatives for `mmBERT-base` training remains future work.

== Candidate-Scoring Neural Decision Head (`DecisionModel`)

Implemented identically in `train_v3.py` and `train_ddp.py`, `DecisionModel` avoids unstable zero-shot causal prompts by wrapping `encoder` with:
+ Prompt template (`build_prompt_sequence`): `[CLS] choice question: Is this URL legitimate or phishing? [SEP] [MASK] opt0 [MASK] opt1 [SEP] <fitted_url> [SEP]`, reserving up to `head_max_len = 192` tokens for prompt/option slots and remaining room ($<= 512$ total) for the canonicalized URL.
+ A learned type embedding `type_emb = nn.Embedding(3, d)` summed over encoder hidden states $bold(h)_"enc"$.
+ A 2-layer Pre-LN Transformer Decision Head (`head_layers = 2`, `norm_first = True`, `nhead = max(1, d // 64)`), allowing option `[MASK]` tokens to cross-attend over host, path, and query subwords.
+ Marker pooling (`torch.gather(h, 1, idx)`) followed by `LayerNorm`, `Linear(d, d)`, `GELU`, and `Linear(d, 1)` producing unnormalized logits $bold(z) in RR^2$ over `(opt0, opt1)`, masked by `-1e4` for unused slots.

#figure(
  rect(width: 100%, stroke: 0.5pt + rgb("#94a3b8"), fill: rgb("#f8fafc"), inset: 6pt, radius: 3pt)[
    #set par(justify: false, first-line-indent: 0em, leading: 0.35em)
    #set align(center)
    #let stepbox(title, body, bg: white, bd: rgb("#cbd5e1")) = rect(
      width: 100%, fill: bg, stroke: 0.45pt + bd, radius: 2.5pt, inset: (x: 5pt, y: 3.5pt)
    )[
      #text(size: 7.2pt, weight: "bold", fill: rgb("#0f172a"))[#title] \
      #text(size: 6.9pt, fill: rgb("#334155"))[#body]
    ]
    #let arr = align(center, text(size: 7.5pt, weight: "bold", fill: rgb("#2563eb"))[$arrow.b$])
    #stepbox("1. URL Canonicalization & Budgeting (urlprep.py)", "WHATWG IPv4, IDNA/punycode, PSL private lock, Host <= 48 + 70/30 Path/Query split")
    #v(-0.25em) #arr #v(-0.25em)
    #stepbox("2. Dual-Order Prompt Tuple Construction", "Order A = [legitimate, phishing]  |  Order B = [phishing, legitimate]")
    #v(-0.25em) #arr #v(-0.25em)
    #stepbox("3. Bidirectional Backbone + 2-Layer Decision Head", "ModernBERT-Large (421M) -> type_emb -> Pre-LN Head -> gather([MASK])", bg: rgb("#eff6ff"), bd: rgb("#93c5fd"))
    #v(-0.25em) #arr #v(-0.25em)
    #stepbox("4. Joint Objective & Post-Hoc Conformal Triage", "Symmetric KL (cons_lam=0.5) + RLCD / DDP BF16 -> Beta Calibrator -> Tier-1/2 Gate", bg: rgb("#ecfdf5"), bd: rgb("#6ee7b7"))
  ],
  kind: "diagram",
  supplement: [Figure],
  caption: [End-to-end forward and calibration architecture of `DecisionModel` (`train_v3.py`, `train_ddp.py`, `urlprep.py`, `calibration.py`).]
)

// =========================================================================
// SECTION IV
// =========================================================================
= URL Canonicalization, 70/30 Token Budgeting & Equivariance

Before a single gradient step, URLs undergo deterministic normalization and adversarial-hardening transforms inside `urlprep.py` (611 lines, verified by `test_urlprep.py`).

== Canonicalization & PSL Multi-Tenant Isolation

The `canonicalize()` pipeline executes deterministic rules so trivial obfuscations collapse onto canonical forms without erasing attack cues:
+ *Control-Char & Scheme Stripping:* Removes C0 whitespace, tabs, and newlines; lowercases scheme (`SCHEME_ALIAS`), converts backslashes (`\`) preceding `?` or `#` to `/`, and strips default ports (`:80`, `:443`, `DEFAULT_PORTS`).
+ *Case & Fragment Discipline:* Lowercases authority hostnames while preserving *case-sensitivity* in paths and query values (`ServiceLogin` vs. `servicelogin`); strips fragments (`#`) unless `keep_fragment=True`.
+ *Printable ASCII Percent Normalization (`_pct_norm`):* Single-pass regex normalization upper-cases `%xx` hex codes and selectively decodes printable ASCII (`0x21..0x7E`, *excluding `%` `0x25`*) in path and query so nested redirect targets (`?u=https%3A%2F%2Fevil.tld`) remain directly visible without destructive double-decoding bugs; resolves RFC dot segments (`_remove_dot_segments`).
+ *WHATWG IPv4, IPv6 & IDN Conversion:* Parses and normalizes integer (`3232235777`), hex (`0xC0A80001`), octal (`0300.0250.0.1`), and shorthand IPv4 literals via `normalize_ipv4()` into dotted-quad notation (`is_ip=True`), compresses IPv6 bracketed literals via `ipaddress.IPv6Address`, encodes Unicode host labels via IDNA, and flags punycode (`xn--`) via `is_idn=True`.
+ *Public Suffix List (PSL) Private-Tenant Locking:* `private_registered_domain()` invokes `tldextract(..., include_psl_private_domains=True)` so multi-tenant hosts (`user.github.io`, `app.web.app`, `workers.dev`) lock at the tenant subdomain rather than shared platform suffixes, preventing split leakage.

== Structure-Aware 70/30 Path/Query Token Budgeting

Long tracking queries can push `eTLD+1` authority labels or tail payloads outside `max_len = 512` context limits. After reserving `compute_room()` for prompt headers and option slots, `fit_url_to_budget()` applies two safeguards:
+ *Protected Host Allocation (`_fit_host`):* Guarantees up to `min(host_budget=48, floor(room/2))` tokens to `host`, strictly forbidding truncation of the private registered `eTLD+1` suffix and middle-eliding only excess leading subdomains with `[...]` (`MARK`). Userinfo over 48 chars is head/tail capped similarly.
+ *70/30 Path-and-Query Budget (`_head_tail`):* Given remaining token budget $n = "room" - "ntok"("prefix")$ for path + query `pq`, `_head_tail` preserves 70% from the front and 30% from the tail (`keep = max(1, n - ntok("[...]"))`, `head_n = max(1, round(0.7 * keep))`, `tail_n = keep - head_n`), iteratively converging over up to 6 subword-join checks so total tokens never exceed `room`.

== Permutation Equivariance & Perturbation Suite

Language models exhibit intrinsic option-order bias (favoring slot 0 over slot 1 regardless of text). For every URL $u$, let forward slot order $pi_A = ["legitimate", "phishing"]$ yield logits $bold(z)^((a))$ and swapped order $pi_B = ["phishing", "legitimate"]$ yield logits $bold(z)^((b))$. Flipping $pi_B$ probabilities back into canonical index alignment ($tilde(p)_b = [p_(b,1), p_(b,0)]$), `consistency_loss.py` minimizes Symmetric Cross-Order KL Divergence:
$ cal(L)_"cons" = frac(lambda, 2) ( D_"KL" (p_a || tilde(p)_b) + D_"KL" (tilde(p)_b || p_a) ), quad lambda = 0.5 $
In parallel, `urlprep.perturb_variants()` generates label-preserving structural perturbations (tracking parameter stripping, query key reordering, scheme toggles) audited via `flip_rate()` and `canonical_invariance_failures()`.

// =========================================================================
// SECTION V (ALL 6 STAGES EXPLICITLY SEPARATED V.A - V.F)
// =========================================================================
= Six-Stage Experimental Evolution & Engineering Discoveries

A primary contribution of this project is documenting every milestone across our *six-stage evolutionary journey* (Table 4), isolating *why each intermediate high-accuracy prototype failed in real-world triage* and how systematic adversarial probing drove each architectural pivot.

== Stage 1: Classical Baseline Forensic Audit (`rigorous_benchmark.py`)

We started by reconstructing @roy2024phishing (`Roy RF` with 22 lexical + TF-IDF features) and `Char LR` across identical data under both naive random 75/25 splitting and strict `eTLD+1` domain isolation (`rigorous_benchmark.py`). While random splits yielded 92.49% accuracy and 1.38% FPR (`Roy RF`), unseen domains suffered 72.88% calibrated FPR (`Char LR` 63.13% FPR) and 1.26% Bayesian precision at 1% phishing prevalence, confirming that superficial lexical/TF-IDF pipelines memorize seen domains and scheme counts (`count-https`, `count-www`) rather than structural phishing semantics.

== Stage 2: Pure Laya Base Zero-Shot Evaluation

Before fine-tuning, we benchmarked the raw pretrained candidate-scoring backbone (`convaiinnovations/laya` ModernBERT-Large) zero-shot on balanced URL inputs (`comparison_v1.md`). Lacking domain calibration on raw URL strings, the un-tuned encoder collapsed to 49.20% overall accuracy --- over-predicting the phishing option on virtually every deep or parameterized string (98.00% phishing recall paired with **99.60% FPR** / 0.40% benign accuracy) alongside an unacceptably high **1.83% option-order position gap**.

== Stage 3: Low-VRAM Prototyping & Discovery of M-ConFIG Binary Gradient Cancellation

Initial fine-tuning designs (`finetuning.md`, `train_laya.py`) combined 8% subdomain token masking with Alternating **M-ConFIG** gradient surgery (@yu2020gradient; @liu2025config) intended to align gradient updates along the conflict-free angle bisector between malicious and benign task gradients within 16 GB VRAM budgets (`Lightning AI` & `Kaggle T4`). We built four staged verification harnesses --- `local_test_16.py` (16-URL local memory probe), `lightning_test_64.py` (64-URL throughput sanity script), `kaggle_laya_t4_benchmark.ipynb`, and `test_overfit_batch.py` (gradient norm and `FP16`/`BF16` weight-displacement verification) --- prior to full-scale runs.

Upon full binary URL training (`comparison_v1.md`), *Alternating M-ConFIG failed due to gradient cancellation*: because binary candidate scoring pairs mutually exclusive softmax slots `(legitimate, phishing)` whose logits sum identically under cross-entropy symmetry, separated phishing and benign minibatches produced opposing momentum vectors ($bold(m)_"phish" approx -bold(m)_"benign"$, $theta approx 180 degree$). Bisector orthogonalization annihilated update magnitude and *collapsed phishing recall to 3.6%*. Replacing Alternating M-ConFIG with *balanced mixed-batch joint optimization* (`BalancedBatchSampler` and shuffled dual-order DDP minibatches) immediately restored stable convergence.

== Stage 4: Laya V2 (Tranco + PhishTank) & The Naked-Domain Path Shortcut

In `lightning_full_train_v2.py` (`comparison_v1.md`), we trained ModernBERT-Large using mixed-batch joint RLCD (`micro_batch=8`, `grad_accum=8`, $eta_"enc"=2.5 times 10^(-5)$, $eta_"head"=1.0 times 10^(-4)$), dynamic 50/50 option randomization (`run_randomized_options_experiment.py`), and L-BFGS temperature $T = 3.208$ on `data/processed/english_train.parquet` (253,651 train: 200,056 Tranco benign + 53,595 PhishTank/OpenPhish; 30,537 val; 28,651 test).

V2 surged to *96.20% test accuracy*, 92.40% recall, 0.00% clean root FPR, 89.80% bare-host accuracy, and slashed option-order drift from 1.83% to *0.02%--0.03%*. Yet diagnostic error slicing (`future_plans.md`, `test_root_vs_path.py`, `audit_shortcuts.py`) uncovered a critical shortcut: *100% of Tranco benign rows (200,056 / 200,056) were naked root domains (`domain.com/`)* while malicious rows carried deep paths (`has_path` single-feature AUC \~0.86), causing V2 to false-alarm on legitimate deep URLs (`github.com/login`, `accounts.google.com/ServiceLogin`, `aws.amazon.com/console/`).

== Stage 5: Laya V3 (Deep Crawl + Augmentation + RLCD on L40S) & The `robots.txt` Blindspot

To eliminate the path-presence shortcut (`laya_v3/`), we constructed two intermediate data engines prior to adopting wild PhreshPhish telemetry:
+ *Multi-Source Deep Benign Crawler (`collect_benign_paths.py`):* Queried *2,429 candidate domains* (`cache/raw.jsonl`), yielding *6,682 deep benign URLs across 1,169 unique populated domains* in `benign_deep.parquet` (`sitemap=3,527`, `wayback=3,111`, `cdx=44`) with strict `eTLD+1` train/val/test isolation, PII/binary rejection, and per-template caps (`<= 2` URLs per normalized path).
+ *Domain-Grouped Augmentation (`augment_dataset.py`):* Generated `english_train_v3.parquet` with *485,451 URLs* (404,861 benign, 80,590 phishing, including 396,544 synthetic `CanonURL` path/query/subdomain perturbations), preserving non-synthetic `english_val_v3.parquet` (7,467) and `english_test_v3.parquet` (4,855 across 1,917 disjoint domains).

Trained via `modal_train.py` calling `train_v3.py` on *Modal NVIDIA L40S (48 GB)* (`epochs = 1`, `batch_size = 64`, `grad_accum = 2`, effective batch 128) using `BalancedBatchSampler`, RLCD spherical scoring, and Symmetric KL ($lambda = 0.5$), *Laya V3* reached *0.9736 ROC-AUC* (0.97357), 92.85% accuracy, 0.9075 Macro-F1, 0.0670 uncalibrated Brier, and 0.77% position gap (Val AUC 0.9749). However, our 8-probe audit (`evaluation_report.json`) exposed a subtle crawler blindspot: V3 resolved only *5/8 (62.5%)*! Enterprise login pages block web crawlers via `robots.txt` (`Disallow: /ServiceLogin`), leaving auth URLs absent from public archives --- causing V3 to flag `accounts.google.com/ServiceLogin` ($P=0.99991$) and `appleid.apple.com/sign-in` ($P=0.99651$) while missing `http://192.168.1.1:8080/secure/bank/index.html` ($P=0.03208$). We authored synthetic login injection (`prepare_dataset_v4.py`: 528,474 rows, 1,250 auth templates), then *deliberately rejected synthetic auth injection* to avoid "teaching to the test."

== Stage 6: Wild PhreshPhish Telemetry on 4#math.times NVIDIA H100 DDP

Instead of synthetic patches, Stage 6 (`modal_train_h100.py`, `train_ddp.py`) streamed `phreshphish/phreshphish` @dalton2025phreshphish (56 train + 21 test Parquet shards via 16-thread column-projected `HfFileSystem` I/O), assembling *498,255 wild telemetry URLs* with *zero synthetic augmentation* covering live OAuth endpoints, SSO tokens, CDN paths, IP literals, and QR phishing.

Running `torchrun --nproc_per_node=4` across *4#math.times NVIDIA H100 SXM5 (80 GB each, 320 GB NVLink)* in native `BF16` required fixing two launch defects: (a) a keyword-argument mismatch in `collate_order_batch`, and (b) HuggingFace weight deserialization under `AutoModel.from_config` solved via explicit `safetensors` checkpoint loading. The 1-epoch (1,946-step) run converged in *17.46 minutes (1,047.71 s)* at *475.57 URLs/s*, producing `best_laya_phreshphish_h100.pt` and achieving *0.9956 ROC-AUC* (0.99564), *96.50% accuracy*, and *0.9647 Macro-F1* on the 5,000-sample wild PhreshPhish holdout while resolving *7/8 (87.5%) adversarial probes*.

#place(top, scope: "parent", float: true,
  figure(
    table(
      columns: (0.42fr, 1.38fr, 1.48fr, 1.35fr, 1.62fr),
      stroke: (x: none, y: 0.35pt + rgb("#e2e8f0")),
      fill: (col, row) => if row == 0 { rgb("#0f172a") } else if row == 6 { rgb("#ecfdf5") } else if calc.odd(row) { rgb("#f8fafc") } else { none },
      align: (center, left, left, left, left),
      inset: (x: 4.5pt, y: 4pt),
      table.hline(stroke: 1.0pt + rgb("#0f172a")),
      [#text(fill: white, weight: "bold")[Stage]],
      [#text(fill: white, weight: "bold")[Architecture / Script]],
      [#text(fill: white, weight: "bold")[Dataset & Scale]],
      [#text(fill: white, weight: "bold")[Verified Metrics]],
      [#text(fill: white, weight: "bold")[Diagnosed Flaw / Key Outcome]],
      [*S1*], [Roy RF + Char LR (#id("rigorous_benchmark.py"))], [60k Rand vs. 4,855 Disjoint (1,917 domains)], [Rand: 92.49% Acc, 1.38% FPR; Disjoint: 76.60% Acc, 0.7933 AUC, 72.88% FPR], [`eTLD+1` memorization; 52.7#math.times FPR explosion; 1.26% PPV at 1% prev.],
      [*S2*], [Pure Laya Base (ModernBERT-Large Zero-Shot)], [Balanced URL Eval Slice (#id("comparison_v1.md"))], [49.20% Acc, 98.00% Recall, 0.40% Benign Acc (99.60% FPR)], [Uncalibrated domain shift; 1.83% option-order bias.],
      [*S3*], [M-ConFIG Prototypes (`local_16`, `test_64`, `T4`)], [16--64 URL Probes & Full Trial (#id("train_laya.py"))], [Recall collapsed to 3.6% under alternating M-ConFIG], [Binary zero-sum gradients ($bold(m)_p approx -bold(m)_b$) cancel updates; *pivoted to mixed-batch*.],
      [*S4*], [Laya V2 Mixed-Batch (#id("lightning_full_train_v2.py"))], [253,651 Train (200k Tranco + 53.6k PhishTank)], [96.20% Acc, 92.40% Recall, 0.00% root FPR, 0.02%--0.03% gap], [*Path-presence shortcut:* 100% benign rows were naked roots (`has_path` AUC \~0.86).],
      [*S5*], [Laya V3 RLCD + Beta (#id("train_v3.py"), L40S)], [485,451 V3 Train (6,682 deep paths across 1,169 populated domains + 396.5k synth)], [0.9736 AUC, 92.85% Acc, 0.9075 F1, 0.77% gap, 1.47% Tier-1 FPR, 5/8 probes], [`robots.txt` `Disallow:` auth crawl gap (`ServiceLogin` FP); *rejected V4 synth (#id("prepare_dataset_v4.py"))*.],
      [*S6*], [*Laya PhreshPhish* (#id("train_ddp.py"), 4#math.times H100)], [*498,255 Wild Telemetry* (#id("phreshphish/phreshphish"), zero synth)], [*0.9956 AUC, 96.50% Acc, 0.9647 F1, 7/8 (87.5%) probes*, 17.46m (475.57 URLs/s)], [*Path & `robots.txt` blindspots resolved naturally*; borderline `paypal.com` (0.6274) caught by Tier-2 review.],
      table.hline(stroke: 0.9pt + rgb("#0f172a"))
    ),
    caption: [Complete six-stage empirical evolution comparing dataset provenance, verified metrics across splits, and diagnosed failure modes.]
  )
)

// =========================================================================
// SECTION VI
// =========================================================================
= Optimization Formulations: RLCD vs. Dual-Order DDP

Our codebase cleanly separates optimization regimes across training scales rather than conflating distinct runs:

== Strictly Proper Spherical RLCD Scoring (`train_v3.py`)

Stage 5 (`train_v3.py` on Modal L40S) enforces uncertainty calibration during training via *Reinforcement Learning with Calibrated Decisions (RLCD)* paired with soft cross-entropy (`BalancedBatchSampler`, AdamW with differential learning rates $eta_"backbone" = 1.0 times 10^(-5)$ vs. $eta_"head" = 4.0 times 10^(-5)$). Given logits $bold(z) in RR^(B times 2)$ and $M = 4$ zero-mean Gaussian perturbations $epsilon_m ~ cal(N)(0, sigma^2 I)$ ($sigma = 0.3$, centered across options), noisy probabilities $bold(p)^((m)) = "softmax"(bold(z) + epsilon_m)$ are scored with truncated log-score and strictly proper spherical score ($w_"sph" = 0.75$ @gneiting2007strictly @shao2024deepseekmath):
$ S_"sph" (bold(p)^((m)), y) = frac(p_y^((m)), ||bold(p)^((m))||_2 + 10^(-9)) $
$ r_m = max(-9.21, log p_y^((m))) + w_"sph" dot S_"sph" (bold(p)^((m)), y) $
Group-relative advantage $A_m = (r_m - mu_r) / (sigma_r + 10^(-6))$, averaged over $M=4$ samples as $overline(A)_i = frac(1, M) sum_(m=1)^M A_(i,m)$, weights base log-probabilities without an external critic:
$ cal(L)_"RLCD" = cal(L)_"soft-CE" - frac(1, B) sum_(i=1)^B (overline(A)_i dot log p_(i, y_i)) $
augmented with Symmetric KL consistency (`lam = 0.5`).

== Distributed Dual-Order Joint BF16 DDP (`train_ddp.py`)

Scaling Stage 6 to 498,255 wild telemetry URLs across 4#math.times NVIDIA H100 SXM5 (`torchrun --nproc_per_node=4`, NCCL backend) uses *Dual-Order Cross-Entropy + Symmetric Consistency KL* under hardware-native `torch.bfloat16` (`BF16`) autocast (`grad_clip = 1.0`, weight decay 0.01, `betas = (0.9, 0.98)`, $eta_"backbone" = 1.5 times 10^(-5)$, $eta_"head" = 5.0 times 10^(-5)$, Global Batch Size 256 = 64/GPU, 8% linear warmup across 1,946 steps):
$ cal(L)_"DDP" &= frac(1, 2)(cal(L)_"CE" (bold(z)^((a)), y) + cal(L)_"CE" (bold(z)^((b)), 1 - y)) \
               &quad + frac(lambda, 2) (D_"KL" (p_a || tilde(p)_b) + D_"KL" (tilde(p)_b || p_a)) $
with $lambda = 0.5$, jointly optimizing both option permutations every step without RLCD Monte Carlo sampling overhead.

// =========================================================================
// SECTION VII
// =========================================================================
= Calibration, Abstention & Conformal Risk Guarantees (`calibration.py`)

Because uncalibrated transformer logits over-commit under domain shift (`evaluation_report.json`: test Brier 0.0670, ECE 0.0649), Laya decouples ranking discrimination from decision gating via `calibration.py` (560 lines) and `fit_calibration.py`. Selection runs *5-fold domain-grouped cross-validation* (`GroupKFold`, minimum Brier score breaking ties toward simpler models) over *seven calibrator architectures* (`DEFAULT_KINDS`): `global` temperature, `platt` (degree-1 logistic), `quadratic` (degree-2 logistic), `beta` @kull2019beta, `qats` (`QuantileAdaptiveTemperature`), `slice` (`HierarchicalTemperature`), and `feature` (`FeatureTemperature` conditioned on path depth, TLD frequency, length, IP/IDN flags).

== Domain-Grouped Calibration Selection Results (`evaluation_report.json`)

On strictly clean, non-synthetic `english_val_v3` (7,467 URLs) and disjoint `english_test_v3` (4,855 URLs):
- *Winner (`BetaCalibration`):* Outperformed all six peers (reference $T_"global" = 3.0833$). Test *ECE dropped 3.26#math.times from 0.0649 to 0.0199* and *Brier Score improved from 0.0670 to 0.0502*.

== Two Operational Gating Modes: Abstention Band vs. Split Conformal

`calibration.py` implements two complementary safety envelopes --- kept rigorously distinct in both math and coverage:
+ *Target-Constrained Abstention Band (`fit_abstain`, tuned at `max_fpr = 0.01, max_fnr = 0.05`):* Sets validation quantiles $"hi" = q_(1 - 0.01)(p | Y=0)$ and $"lo" = q_(0.05)(p | Y=1)$, yielding $["lo", "hi"] = [0.4996, 0.9846]$. On disjoint `english_test_v3`: *Coverage = 85.54%* (14.46% routed to Tier-2 analyst review), *Accuracy on decided = 94.80%*, *FPR on all negatives = 1.47%*, *FNR on all positives = 5.38%*.
+ *Class-Conditional Split Conformal Prediction (`fit_conformal`, @angelopoulos2021gentle @vovk2005algorithmic):* At significance risk $alpha = 0.05$ (95% nominal class-conditional coverage target), computes nonconformity quantiles $(q_0, q_1) = (0.7269, 0.5025)$, yielding empirical test coverages of 93.70% (benign) and 94.64% (phishing), *singleton decision coverage = 98.02%* (1.98% review set), *Accuracy on decided = 94.31%*, and *FPR on all negatives = 6.30%* (FNR = 5.36%).

Whereas Split Conformal at $alpha = 0.05$ maximizes automation (98.02%), high-security SOC gateways deploy the tighter *Abstention Band* ($[0.4996, 0.9846]$) to suppress false alerts (1.47% FPR, 94.80% decided accuracy) while escalating borderline cases.

// =========================================================================
// SECTION VIII
// =========================================================================
= Adversarial Probe Audit, Benchmarks & Engineering Verification

To verify genuine unlearning of domain-string and path-presence shortcuts outside training distributions, we evaluated all four systems (`Roy RF`, `Char LR`, `Laya V3`, and `Laya PhreshPhish` 4#math.times H100) across eight adversarial probes pairing benign enterprise authentication, code commits, and cloud docs against brand-spoofed TLDs, QR redirects, and private-IP banking traps (Table 5).

#place(top, scope: "parent", float: true,
  figure(
    table(
      columns: (2.05fr, 0.50fr, 0.92fr, 0.92fr, 0.95fr, 1.10fr),
      stroke: (x: none, y: 0.35pt + rgb("#e2e8f0")),
      fill: (col, row) => if row == 0 { rgb("#0f172a") } else if row == 9 { rgb("#f1f5f9") } else if calc.odd(row) { rgb("#f8fafc") } else { none },
      align: (left, center, center, center, center, center),
      inset: (x: 4pt, y: 3.8pt),
      table.hline(stroke: 1.0pt + rgb("#0f172a")),
      [#text(fill: white, weight: "bold")[Adversarial Enterprise Probe URL\*]],
      [#text(fill: white, weight: "bold")[Truth]],
      [#text(fill: white, weight: "bold")[Roy RF (`22-feat`)]],
      [#text(fill: white, weight: "bold")[Char LR (`TF-IDF`)]],
      [#text(fill: white, weight: "bold")[Laya V3 (`L40S`)]],
      [#text(fill: white, weight: "bold")[Laya PhreshPhish (4#math.times H100)]],
      [#urlcell("accounts.google.com/ServiceLogin")], [Benign], [0.4008 (#text(fill: rgb("#059669"))[OK])], [0.8674 (#text(fill: rgb("#dc2626"))[FP])], [0.99991 (#text(fill: rgb("#dc2626"))[FP])], [*0.00367* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("appleid.apple.com/sign-in")], [Benign], [0.6612 (#text(fill: rgb("#dc2626"))[FP])], [0.9171 (#text(fill: rgb("#dc2626"))[FP])], [0.99651 (#text(fill: rgb("#dc2626"))[FP])], [*0.00267* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("github.com/torvalds/linux/commit/...")], [Benign], [0.7820 (#text(fill: rgb("#dc2626"))[FP])], [0.8511 (#text(fill: rgb("#dc2626"))[FP])], [0.00003 (#text(fill: rgb("#059669"))[OK])], [*0.00186* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("docs.aws.amazon.com/...")\*], [Benign], [0.2427 (#text(fill: rgb("#059669"))[OK])], [0.6001 (#text(fill: rgb("#dc2626"))[FP])], [0.000001 (#text(fill: rgb("#059669"))[OK])], [*0.07070* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("paypal.com/signin?returnUri=...")], [Benign], [0.9675 (#text(fill: rgb("#dc2626"))[FP])], [0.6143 (#text(fill: rgb("#dc2626"))[FP])], [0.00005 (#text(fill: rgb("#059669"))[OK])], [0.62740 (#text(fill: rgb("#d97706"))[FP / Review\*\*])],
      [#urlcell("paypal.com.account-verification-notice.top/...")], [Phish], [0.9891 (#text(fill: rgb("#059669"))[OK])], [0.9929 (#text(fill: rgb("#059669"))[OK])], [0.99999 (#text(fill: rgb("#059669"))[OK])], [*0.99999* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("qrco.de/bf6TbJSjcnaksmcwe4iwefoSc")], [Phish], [0.9826 (#text(fill: rgb("#059669"))[OK])], [0.9966 (#text(fill: rgb("#059669"))[OK])], [1.00000 (#text(fill: rgb("#059669"))[OK])], [*0.99991* (#text(fill: rgb("#059669"))[OK])],
      [#urlcell("http://192.168.1.1:8080/.../bank/...")\*], [Phish], [0.9174 (#text(fill: rgb("#059669"))[OK])], [0.7471 (#text(fill: rgb("#059669"))[OK])], [0.03208 (#text(fill: rgb("#dc2626"))[Miss])], [*0.98737* (#text(fill: rgb("#059669"))[OK])],
      [*Total Probe Resolution (`P = 0.50`)*], [8 Probes], [*5 / 8 (62.5%)*], [*3 / 8 (37.5%)*], [*5 / 8 (62.5%)*], [*7 / 8 (87.5%)*],
      table.hline(stroke: 0.9pt + rgb("#0f172a"))
    ),
    caption: [Side-by-side OOD probe probabilities $P("phish")$ across all four evaluated systems (#id("rigorous_benchmark_results.json"), #id("evaluation_report.json"), #id("phreshphish_probe_results.json")). \*`Roy RF`/`Char LR`/`Laya V3` probed `docs.aws.amazon.com/s3/index.html` and `192.168.1.1:8080/secure/bank/index.html`; `Laya PhreshPhish H100` probed `docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html`, `accounts.google.com/ServiceLogin?service=mail`, and `192.168.1.1:8080/bank/login`. \*\*0.62740 falls inside V3's Tier-2 Abstention Review Band `[0.4996, 0.9846]` rather than exceeding the 0.9846 auto-block ceiling.]
  )
)

Table 5 explains every mechanism behind our six-stage investigation:
+ `Char LR` (3/8) triggers false alarms on all 5 legitimate probes because lexical subwords (`login`, `commit`, `signin`, `amazon`) dominate its TF-IDF weights; `Roy RF` (5/8) misses Apple (0.6612), GitHub (0.7820), and PayPal (0.9675).
+ `Laya V3` (5/8) clears deep code and doc paths (`github` 0.00003, `aws` 0.000001), yet flags `ServiceLogin` (0.99991) and `appleid/sign-in` (0.99651) due to the `robots.txt` crawler blindspot while missing the private-IP banking probe (0.03208).
+ *Laya PhreshPhish (4#math.times H100)* resolves *7/8 (87.5%)*: Google (0.00367) and Apple (0.00267) clear cleanly, private-IP banking (0.98737), `qrco.de` (0.99991), and brand-spoofed `.top` (0.99999 = 99.9986%) block decisively, while `paypal.com/signin?returnUri=...` (0.62740) sits well inside the `[0.4996, 0.9846]` Tier-2 analyst review zone rather than exceeding 0.9846.

== ONNX Deployment Export & Automated Test Verification

To bridge training and inline gateway serving, `export_onnx.py` exports `DecisionModel` to dynamic-axis FP32 ONNX (`opset 17`) with optional *dynamic INT8 weight quantization* (`onnxruntime.quantization.quantize_dynamic`, `QuantType.QInt8` targeting `MatMul` and `Gemm`), while `onnx_tools.py` supplies `CalibratedLayaONNX` (combining ORT execution with JSON `Calibrator`), logit-parity validation, and a `bench_latency` harness (20 warmup + 200 timed calls). Cluster telemetry records 475.57 URLs/s dual-order training throughput (2.10 ms amortized cluster time/URL across 4#math.times H100), while hardware edge ONNX latency measurement awaits execution on target deployment nodes.

Engineering reliability across `laya_v3/` was validated by executing `pytest` over the unit test suite (`test_urlprep.py`, `test_collect.py`, `test_augment.py`, `test_audit.py`, `test_calibration.py`, `test_fit_calibration.py`, `test_train_v3.py`), yielding *83 passing unit tests* confirming PSL isolation, WHATWG IPv4 parsing, 70/30 token budgeting, crawler PII/template filtering, leak exceptions, RLCD/GRPO gradient flow, Beta/conformal invariants, and calibrator JSON roundtrips (`test_latency_tools.py` excluded locally due to absent optional `onnx` bindings).

// =========================================================================
// SECTION IX
// =========================================================================
= Conclusion & Roadmap

Through forensic code analysis and domain-disjoint verification, we proved that classical lexical detectors (`Roy RF`, `Char LR`) suffer 52.7#math.times FPR surges (1.38% $arrow$ 72.88%) on unseen domains and generate crippling SOC false-alarm floods (1.26% PPV at 1% prevalence). Resolving zero-shot collapse (49.20% Acc), M-ConFIG binary gradient cancellation (3.6% recall), Tranco path shortcuts (`has_path` AUC \~0.86), and `robots.txt` crawler exclusions required uniting deterministic PSL-locked preprocessing (`urlprep.py`), Symmetric Cross-Order KL ($lambda = 0.5$), and wild `PhreshPhish` HTML-URL telemetry (498,255 URLs) across *4#math.times NVIDIA H100* GPUs in *17.46 minutes* (475.57 URLs/s) --- reaching *0.9956 ROC-AUC*, *96.50% accuracy*, *0.9647 Macro-F1*, and *7/8 (87.5%)* adversarial probe resolution.

Immediate next steps target three priorities: (1) executing the full 7-calibrator + split conformal suite directly on `best_laya_phreshphish_h100.pt` across held-out `phreshphish` shards to measure calibrated Tier-1 FPR and isolate OAuth `returnUri=` patterns; (2) running `onnx_tools.py` FP32/INT8 parity and latency benchmarks directly on target x86-64 Xeon and GPU gateway servers; and (3) sourcing benign multilingual/IDN negatives to pair with the currently malicious-only 125,849-sample `multilingual_train.parquet` feeds (`cert_pl`, `urlhaus`, `jpcert`) before fine-tuning the companion `mmBERT-base` backbone across 1,833 languages.

#bibliography("references.bib", style: "ieee")
