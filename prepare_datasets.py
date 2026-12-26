"""
Production Data Preparation & Domain-Disjoint Splitting Pipeline
Reads raw feeds from A:/New folder (2)/url.pdf/data/raw/
Applies:
  1. RFC 3986 Syntax Normalization & Tracking De-noising.
  2. Public Suffix & eTLD+1 Domain Extraction (tldextract).
  3. Platform Abuse Disambiguation (Shared hosting protection).
  4. Strict eTLD+1 GroupShuffleSplit (Train 80% / Val 10% / Test 10%).
Saves to A:/New folder (2)/url.pdf/data/processed/ in Parquet format.
"""

import os
import re
import csv
import zipfile
import logging
from pathlib import Path
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
import pandas as pd
import numpy as np
import tldextract

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("DataPrep")

BASE_DIR = Path("A:/New folder (2)/url.pdf/data").resolve()
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Shared multi-tenant cloud platforms that should never have their root domain labeled malicious
MULTI_TENANT_ROOTS = {
    "google.com", "github.io", "github.com", "weebly.com", "wixsite.com",
    "firebaseapp.com", "pages.dev", "azurewebsites.net", "amazonaws.com",
    "r2.dev", "workers.dev", "appspot.com", "blogspot.com", "wordpress.com"
}

TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"}


def sanitize_url(raw_url: str) -> str:
    """Normalizes URL syntax, lowercases host, and strips tracking parameters and fragments."""
    if not isinstance(raw_url, str):
        return ""
    u = raw_url.strip()
    if not u:
        return ""
    if not (u.startswith("http://") or u.startswith("https://")):
        u = "https://" + u

    try:
        parsed = urlparse(u)
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        if not netloc or ":" in netloc.split("]")[0] and not netloc.startswith("["):
            # strip non-standard port or invalid host
            netloc = netloc.split(":")[0]

        # Filter out local private IPs and non-routable hosts
        if netloc in {"localhost", "127.0.0.1", "0.0.0.0"} or netloc.startswith("192.168.") or netloc.startswith("10."):
            return ""

        # Filter tracking parameters
        clean_query = []
        if parsed.query:
            q_pairs = parse_qsl(parsed.query, keep_blank_values=True)
            clean_query = [(k, v) for k, v in q_pairs if k.lower() not in TRACKING_PARAMS]
        new_query = urlencode(clean_query)

        # Path normalization: ensure trailing slash on root
        path = parsed.path if parsed.path else "/"

        clean = urlunparse((scheme, netloc, path, parsed.params, new_query, ""))
        return clean
    except Exception:
        return ""


def extract_registered_domain(url: str, extractor) -> str:
    """Extracts the registered base domain (eTLD+1) using the public suffix list."""
    try:
        ext = extractor(url)
        if ext.registered_domain:
            return ext.registered_domain.lower()
        return ext.domain.lower()
    except Exception:
        return ""


def load_english_raw(extractor) -> pd.DataFrame:
    """Loads and sanitizes raw English feeds."""
    logger.info("Loading English threat and benign feeds...")
    records = []

    # 1. PhishTank (Malicious)
    pt_file = RAW_DIR / "english" / "phishtank_valid.csv"
    if pt_file.exists():
        logger.info(f"Parsing PhishTank: {pt_file.name}")
        df_pt = pd.read_csv(pt_file, usecols=["url", "verified"], dtype=str, on_bad_lines="skip")
        df_pt = df_pt[df_pt["verified"].str.lower() == "yes"]
        for u in df_pt["url"].dropna():
            clean_u = sanitize_url(u)
            if clean_u:
                records.append({"url": clean_u, "label": 1, "source": "phishtank"})

    # 2. OpenPhish (Malicious)
    op_file = RAW_DIR / "english" / "openphish_live.txt"
    if op_file.exists():
        logger.info(f"Parsing OpenPhish: {op_file.name}")
        with open(op_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                clean_u = sanitize_url(line.strip())
                if clean_u:
                    records.append({"url": clean_u, "label": 1, "source": "openphish"})

    # 3. Tranco Top 1M (Benign)
    tranco_zip = RAW_DIR / "english" / "tranco_top1m.csv.zip"
    if tranco_zip.exists():
        logger.info(f"Parsing Tranco Top 1M from zip...")
        with zipfile.ZipFile(tranco_zip) as z:
            csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
            with z.open(csv_name) as f:
                reader = csv.reader(line.decode("utf-8", errors="ignore") for line in f)
                # Sample up to 250,000 benign to maintain balanced class ratio with malicious
                count = 0
                for row in reader:
                    if len(row) >= 2:
                        domain = row[1].strip()
                        clean_u = sanitize_url("https://" + domain + "/")
                        if clean_u:
                            records.append({"url": clean_u, "label": 0, "source": "tranco"})
                            count += 1
                            if count >= 250000:
                                break

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} total English samples before deduplication.")
    return df


def load_multilingual_raw(extractor) -> pd.DataFrame:
    """Loads and sanitizes raw Multilingual feeds."""
    logger.info("Loading Multilingual threat and regional feeds...")
    records = []

    # 1. CERT Polska (Malicious)
    cert_file = RAW_DIR / "multilingual" / "cert_pl_domains.txt"
    if cert_file.exists():
        logger.info(f"Parsing CERT Polska: {cert_file.name}")
        with open(cert_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                d = line.strip()
                if d and not d.startswith("#"):
                    clean_u = sanitize_url("https://" + d + "/")
                    if clean_u:
                        records.append({"url": clean_u, "label": 1, "source": "cert_pl"})

    # 2. URLhaus (Malicious)
    uh_file = RAW_DIR / "multilingual" / "urlhaus_recent.csv"
    if uh_file.exists():
        logger.info(f"Parsing URLhaus: {uh_file.name}")
        with open(uh_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_str = line.strip()
                if line_str.startswith("#") or not line_str:
                    continue
                parts = [p.strip('"\r\n') for p in line_str.split('","')]
                if len(parts) >= 3:
                    u = parts[2]
                    clean_u = sanitize_url(u)
                    if clean_u:
                        records.append({"url": clean_u, "label": 1, "source": "urlhaus"})

    # 3. JPCERT/CC (Malicious)
    jp_file = RAW_DIR / "multilingual" / "jpcert_feed.txt"
    if jp_file.exists():
        logger.info(f"Parsing JPCERT/CC: {jp_file.name}")
        df_jp = pd.read_csv(jp_file, on_bad_lines="skip")
        url_col = [c for c in df_jp.columns if "url" in c.lower()]
        if url_col:
            for u in df_jp[url_col[0]].dropna():
                clean_u = sanitize_url(u)
                if clean_u:
                    records.append({"url": clean_u, "label": 1, "source": "jpcert"})

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} total Multilingual samples before deduplication.")
    return df


def domain_disjoint_split(df: pd.DataFrame, extractor, track_name: str):
    """Splits dataset into 80% Train, 10% Val, 10% Test strictly grouped by eTLD+1."""
    logger.info(f"Applying domain-disjoint splitting for {track_name}...")
    
    # Global Deduplication on raw URL
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

    # Extract eTLD+1 registered domain
    logger.info("Extracting registered base domains (eTLD+1)...")
    df["domain"] = df["url"].apply(lambda u: extract_registered_domain(u, extractor))
    
    # Filter out empty domains
    df = df[df["domain"] != ""].reset_index(drop=True)

    # Multi-tenant root protection:
    # If a URL is labeled malicious on a multi-tenant root, verify it has a distinct subpath
    drop_indices = []
    for idx, row in df.iterrows():
        if row["label"] == 1 and row["domain"] in MULTI_TENANT_ROOTS:
            parsed = urlparse(row["url"])
            if parsed.path in {"", "/"}:
                drop_indices.append(idx)
    if drop_indices:
        logger.info(f"Dropped {len(drop_indices)} multi-tenant root domain false alarms.")
        df = df.drop(index=drop_indices).reset_index(drop=True)

    # Unique domains
    unique_domains = df["domain"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_domains)

    n_domains = len(unique_domains)
    train_end = int(0.80 * n_domains)
    val_end = int(0.90 * n_domains)

    train_domains = set(unique_domains[:train_end])
    val_domains = set(unique_domains[train_end:val_end])
    test_domains = set(unique_domains[val_end:])

    # Guarantee zero domain overlap
    assert len(train_domains.intersection(val_domains)) == 0, "Leakage detected between train and val!"
    assert len(train_domains.intersection(test_domains)) == 0, "Leakage detected between train and test!"
    assert len(val_domains.intersection(test_domains)) == 0, "Leakage detected between val and test!"

    train_df = df[df["domain"].isin(train_domains)].reset_index(drop=True)
    val_df = df[df["domain"].isin(val_domains)].reset_index(drop=True)
    test_df = df[df["domain"].isin(test_domains)].reset_index(drop=True)

    logger.info(f"--- {track_name.upper()} DATASET SPLIT RESULTS ---")
    logger.info(f"Total Unique Registered Domains: {n_domains}")
    logger.info(f"Train Set: {len(train_df)} URLs across {len(train_domains)} domains (Phish: {(train_df['label']==1).sum()}, Benign: {(train_df['label']==0).sum()})")
    logger.info(f"Val Set  : {len(val_df)} URLs across {len(val_domains)} domains (Phish: {(val_df['label']==1).sum()}, Benign: {(val_df['label']==0).sum()})")
    logger.info(f"Test Set : {len(test_df)} URLs across {len(test_domains)} domains (Phish: {(test_df['label']==1).sum()}, Benign: {(test_df['label']==0).sum()})")

    # Save to Parquet
    train_path = PROCESSED_DIR / f"{track_name}_train.parquet"
    val_path = PROCESSED_DIR / f"{track_name}_val.parquet"
    test_path = PROCESSED_DIR / f"{track_name}_test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    logger.info(f"Saved clean splits to {PROCESSED_DIR}")


def main():
    logger.info("Initializing TLD extractor...")
    extractor = tldextract.TLDExtract(cache_dir=str(BASE_DIR / ".tld_cache"))

    # Track 1: English
    df_en = load_english_raw(extractor)
    if not df_en.empty:
        domain_disjoint_split(df_en, extractor, "english")

    # Track 2: Multilingual
    df_multi = load_multilingual_raw(extractor)
    if not df_multi.empty:
        domain_disjoint_split(df_multi, extractor, "multilingual")

    logger.info("=== Dataset Preparation & Domain-Disjoint Splitting Completed Successfully ===")


if __name__ == "__main__":
    main()
