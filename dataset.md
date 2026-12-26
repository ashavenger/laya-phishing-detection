# Curated Dataset Blueprint: 1M English & 1M Multilingual Benchmark

> **Audit Context:** Verified live repositories, verified URLs, and active threat intelligence feeds as of October 2026.  
> **Target Scale:**  
> - **Track 1:** 1,000,000 English-focused URLs (500k Phishing / 500k Benign)  
> - **Track 2:** 1,000,000 Multilingual & Cross-Lingual URLs (500k Phishing / 500k Benign across 100+ languages & IDNs)  
> **Format:** 100% Raw URL strings (Zero manual feature engineering).

---

## Table of Contents
1. [Track 1: English Dataset Ingestion Matrix (1,000,000 Samples)](#1-track-1-english-dataset-ingestion-matrix-1000000-samples)
2. [Track 2: Multilingual Dataset Ingestion Matrix (1,000,000 Samples)](#2-track-2-multilingual-dataset-ingestion-matrix-1000000-samples)
3. [Verified Source Repositories & Direct Download Links](#3-verified-source-repositories--direct-download-links)
   - [Malicious Threat Feeds (Global & Regional)](#a-malicious-threat-feeds-global--regional)
   - [Benign Web Baselines (Global & Country-Specific)](#b-benign-web-baselines-global--country-specific)
   - [Hugging Face Large-Scale Curated Repositories](#c-hugging-face-large-scale-curated-repositories)
4. [Composition & Merge Protocol (500k Malicious / 500k Benign)](#4-composition--merge-protocol-500k-malicious--500k-benign)
5. [Deduplication & Zero-Leakage Splitting Rules](#5-deduplication--zero-leakage-splitting-rules)

---

## 1. Track 1: English Dataset Ingestion Matrix (1,000,000 Samples)

*Target Architecture: `convaiinnovations/laya` (ModernBERT-large, ~421M params)*

| Class | Source | Sample Quota | Ingestion Type | Primary Content & Target Domain |
| :--- | :--- | :---: | :--- | :--- |
| **Phishing** | **OpenPhish Community Feed** | 150,000 | Live Text Stream | Active US/UK zero-day financial & enterprise lures |
| **Phishing** | **PhishTank Validated Archive** | 200,000 | Hourly Gzip CSV | Human-verified English banking, tech, and ecommerce targets |
| **Phishing** | **Hugging Face `ealvaradob/phishing-dataset`** | 150,000 | Parquet / HF Hub | Modern curated English email & SMS phishing URLs |
| **Benign** | **Tranco Top 1M (Global Ranking)** | 350,000 | Daily CSV / ZIP | Top-ranked global legitimate domains and active paths |
| **Benign** | **Cisco Umbrella Top 1M** | 150,000 | Static CSV / ZIP | High-traffic enterprise DNS resolution endpoints |

---

## 2. Track 2: Multilingual Dataset Ingestion Matrix (1,000,000 Samples)

*Target Architecture: `convaiinnovations/laya-multilingual` (mmBERT-base, ~322M params, 100+ languages)*

| Class | Source | Sample Quota | Ingestion Type | Language & Script Coverage |
| :--- | :--- | :---: | :--- | :--- |
| **Phishing** | **JPCERT/CC Phishing Feed** | 100,000 | GitHub Raw / API | Japanese (Kanji/Hiragana/Katakana) & East Asian targets |
| **Phishing** | **CERT Polska (CERT-PL) Blocklist** | 80,000 | Plaintext Feed | European & Slavic language campaigns (Polish, Cyrillic) |
| **Phishing** | **URLhaus (abuse.ch) Global Feed** | 170,000 | Live API CSV | International malware/phishing hosts, non-Latin TLDs |
| **Phishing** | **OpenPhish International Feeds** | 150,000 | Live Stream | Spanish, German, Portuguese, French, Arabic campaigns |
| **Benign** | **Tranco Country-Specific Top Lists** | 250,000 | Tranco API / CSV | Top national domains (`.de`, `.jp`, `.fr`, `.br`, `.in`, `.cn`, `.ru`) |
| **Benign** | **mC4 (Multilingual C4) Extracted URLs** | 250,000 | Hugging Face Hub | Verified legitimate web URLs across 108 international languages |

---

## 3. Verified Source Repositories & Direct Download Links

### A. Malicious Threat Feeds (Global & Regional)

#### 1. OpenPhish Live Feed
* **Official Website:** [https://openphish.com/](https://openphish.com/)
* **Direct Feed Link (Raw TXT):** [https://openphish.com/feed.txt](https://openphish.com/feed.txt)
* **GitHub Community Mirror:** [https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt](https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt)
* **Description:** Plaintext feed updated every 12 hours containing verified active phishing URLs globally. Free for community and academic research.

#### 2. PhishTank Community Database
* **Official Website:** [https://phishtank.org/](https://phishtank.org/)
* **Direct Download Link (Gzip CSV):** [http://data.phishtank.com/data/online-valid.csv.gz](http://data.phishtank.com/data/online-valid.csv.gz)
* **Direct Download Link (JSON Gzip):** [http://data.phishtank.com/data/online-valid.json.gz](http://data.phishtank.com/data/online-valid.json.gz)
* **Description:** Hourly updated archive of community-submitted and human-verified phishing attacks, complete with submission timestamps and target brand metadata.

#### 3. URLhaus (abuse.ch)
* **Official Website:** [https://urlhaus.abuse.ch/](https://urlhaus.abuse.ch/)
* **Direct Recent CSV Dump:** [https://urlhaus.abuse.ch/downloads/csv_recent/](https://urlhaus.abuse.ch/downloads/csv_recent/)
* **Direct Full Database Dump:** [https://urlhaus.abuse.ch/downloads/csv/](https://urlhaus.abuse.ch/downloads/csv/)
* **Community API Portal:** [https://urlhaus-api.abuse.ch/](https://urlhaus-api.abuse.ch/)
* **Description:** Authoritative repository of malicious URLs used for payload delivery and credential redirection, updated every 5 minutes.

#### 4. JPCERT/CC Phishing Feed (Asian / Japanese Campaigns)
* **Official GitHub Repository:** [https://github.com/JPCERTCC/phishurl-list](https://github.com/JPCERTCC/phishurl-list)
* **Direct Raw File Base:** `https://raw.githubusercontent.com/JPCERTCC/phishurl-list/master/{year}/{month}.csv`
* **Description:** Published by the Japan Computer Emergency Response Team Coordination Center. Contains verified phishing campaigns targeting Japanese financial institutions, transportation, and regional telecom providers.

#### 5. CERT Polska (CERT-PL) Malicious Domain List
* **Official Portal:** [https://cert.pl/](https://cert.pl/)
* **Direct Plaintext Blocklist:** [https://hole.cert.pl/domains/domains.txt](https://hole.cert.pl/domains/domains.txt)
* **Description:** Maintained by the Polish national CSIRT. Focuses heavily on European banking fraud, SMS scams, and Central/Eastern European lure sites.

---

### B. Benign Web Baselines (Global & Country-Specific)

#### 1. Tranco Top 1M Ranking (Global)
* **Official Portal:** [https://tranco-list.eu/](https://tranco-list.eu/)
* **Permanent Daily Download Link:** [https://tranco-list.eu/top-1m.csv.zip](https://tranco-list.eu/top-1m.csv.zip)
* **Subdomains Included Link:** Available via [https://tranco-list.eu/](https://tranco-list.eu/) (under custom configuration downloads)
* **Description:** Hardened top-domains list generated by combining Cloudflare Radar, Chrome User Experience Report (CrUX), and public recursive resolvers, averaged over 30 days to resist manipulation.

#### 2. Cisco Umbrella Top 1M
* **Official Portal:** [https://umbrella.cisco.com/](https://umbrella.cisco.com/)
* **Direct S3 Download Link:** [http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip](http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip)
* **Description:** Top 1 million domains resolved globally across Cisco Umbrella's recursive DNS infrastructure.

#### 3. Multilingual C4 (mC4) Benign URL Stream
* **Hugging Face Hub:** [https://huggingface.co/datasets/mc4](https://huggingface.co/datasets/mc4)
* **Description:** A colossal, cleaned version of Common Crawl spanning 108 natural languages. The `url` metadata column provides legitimate, active URLs across non-Latin alphabets and regional top-level domains.

---

### C. Hugging Face Large-Scale Curated Repositories

#### 1. `ealvaradob/phishing-dataset`
* **Repository Link:** [https://huggingface.co/datasets/ealvaradob/phishing-dataset](https://huggingface.co/datasets/ealvaradob/phishing-dataset)
* **Volume:** 800,000+ labeled URL samples.
* **Format:** Parquet / Pandas compatible via `datasets.load_dataset("ealvaradob/phishing-dataset")`.
* **Description:** Modern curated collection of phishing URLs, pre-cleaned and standardized for binary classification.

#### 2. `Anvilogic/URL-Guardian-Dataset`
* **Repository Link:** [https://huggingface.co/datasets/Anvilogic/URL-Guardian-Dataset](https://huggingface.co/datasets/Anvilogic/URL-Guardian-Dataset)
* **Volume:** 400,000+ labeled enterprise URLs.
* **Format:** Parquet / HF Hub.
* **Description:** Enterprise SOC threat intelligence dataset combining URLhaus, PhishTank, and corporate telemetry.

#### 3. `pirocheto/phishing-url`
* **Repository Link:** [https://huggingface.co/datasets/pirocheto/phishing-url](https://huggingface.co/datasets/pirocheto/phishing-url)
* **Volume:** Raw community-submitted phishing URLs.
* **Description:** Pure raw URL collection, ideal for training non-autoregressive transformers without tabular feature overhead.

---

## 4. Composition & Merge Protocol (500k Malicious / 500k Benign)

To maintain statistical balance and prevent model bias toward majority classes, both tracks are assembled as follows:

```
+---------------------------------------------------------------------------------------+
|                                Dataset Assembly Formula                               |
+---------------------------------------------------------------------------------------+
|  TRACK 1 (ENGLISH):                                                                   |
|    - 500,000 Phishing URLs : OpenPhish (150k) + PhishTank (200k) + HF Alvarado (150k) |
|    - 500,000 Benign URLs   : Tranco Top 1M (350k) + Cisco Umbrella (150k)             |
|    = 1,000,000 Total English Balanced Samples                                         |
|                                                                                       |
|  TRACK 2 (MULTILINGUAL):                                                              |
|    - 500,000 Phishing URLs : JPCERT (100k) + CERT-PL (80k) + URLhaus (170k) + OpenPhish (150k)|
|    - 500,000 Benign URLs   : Tranco Country Lists (250k) + mC4 Multi-Language URLs (250k)|
|    = 1,000,000 Total Multilingual Balanced Samples                                    |
+---------------------------------------------------------------------------------------+
```

---

## 5. Deduplication & Zero-Leakage Splitting Rules

To guarantee that this dataset avoids the fatal methodological flaws of the 2024 paper:

1. **Strict Deduplication:**
   - Case-insensitive string deduplication across the entire combined pool.
   - Elimination of trailing slash discrepancies (`https://bank.com/` == `https://bank.com`).
2. **Domain-Disjoint Partitioning:**
   - Group by registered base domain (`eTLD+1`) using Python's `tldextract`.
   - Apply `GroupShuffleSplit` (80% Train, 10% Validation, 10% Test).
   - **Absolute Boundary:** No root domain present in the training set may exist in the validation or test sets.
3. **Format Preserved for Laya Input:**
   ```json
   {
     "state": "https://secure-login.wellsfargo.account-update.xyz/auth",
     "question": "Is this URL phishing or legitimate?",
     "choices": ["legitimate", "phishing"],
     "target": "phishing"
   }
   ```
   *No manual feature extraction, no character counts, no length metrics.*
