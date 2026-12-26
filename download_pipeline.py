"""
Production Data & Model Ingestion Pipeline for Lightning AI (16 GB RAM)
Downloads:
  1. Full Laya Model Checkpoints (English + Multilingual) via Hugging Face snapshot.
  2. Malicious Threat Feeds (OpenPhish, PhishTank, URLhaus, JPCERT, CERT-PL, Hugging Face).
  3. Benign Traffic Feeds (Tranco Top 1M, Cisco Umbrella Top 1M, mC4 Stream).
"""

import os
import sys
import gzip
import shutil
import logging
from pathlib import Path
from typing import Dict, List
import requests
from tqdm import tqdm
from huggingface_hub import snapshot_download
from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("IngestionPipeline")

BASE_DIR = Path("./artifacts_phishing").resolve()
MODEL_DIR = BASE_DIR / "models"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_ENG_DIR = DATA_RAW_DIR / "english"
DATA_MULTI_DIR = DATA_RAW_DIR / "multilingual"

for directory in [MODEL_DIR, DATA_ENG_DIR, DATA_MULTI_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def download_file_stream(url: str, destination_path: Path, chunk_size: int = 1024 * 1024) -> bool:
    """Streams large remote files directly to disk to preserve 16 GB RAM budget."""
    try:
        logger.info(f"Connecting to: {url}")
        headers = {"User-Agent": "PhishingResearch-LightningAI-Crawler/1.0"}
        response = requests.get(url, stream=True, headers=headers, timeout=60)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        with open(destination_path, "wb") as f, tqdm(
            desc=destination_path.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        logger.info(f"Successfully saved to: {destination_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {str(e)}")
        return False


def download_laya_models():
    """Downloads full weights, configs, and tokenizers for both Laya checkpoints."""
    checkpoints = [
        ("convaiinnovations/laya", MODEL_DIR / "laya-english"),
        ("convaiinnovations/laya-multilingual", MODEL_DIR / "laya-multilingual")
    ]
    for repo_id, target_dir in checkpoints:
        logger.info(f"Downloading full checkpoint: {repo_id} -> {target_dir}")
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
                resume_download=True
            )
            logger.info(f"Checkpoint {repo_id} downloaded successfully.")
        except Exception as e:
            logger.error(f"Error downloading {repo_id}: {str(e)}")


def download_english_feeds():
    """Ingests English malicious and benign datasets."""
    logger.info("=== Starting English Feed Ingestion ===")
    
    # 1. OpenPhish (Live Malicious Feed)
    openphish_target = DATA_ENG_DIR / "openphish_live.txt"
    download_file_stream("https://openphish.com/feed.txt", openphish_target)

    # 2. PhishTank (Validated Malicious Database)
    phishtank_gz = DATA_ENG_DIR / "phishtank_valid.csv.gz"
    if download_file_stream("http://data.phishtank.com/data/online-valid.csv.gz", phishtank_gz):
        phishtank_csv = DATA_ENG_DIR / "phishtank_valid.csv"
        logger.info(f"Decompressing {phishtank_gz.name}...")
        with gzip.open(phishtank_gz, "rb") as f_in, open(phishtank_csv, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        phishtank_gz.unlink(missing_ok=True)

    # 3. Tranco Global Top 1M (Benign)
    tranco_zip = DATA_ENG_DIR / "tranco_top1m.csv.zip"
    download_file_stream("https://tranco-list.eu/top-1m.csv.zip", tranco_zip)

    # 4. Cisco Umbrella Top 1M (Benign Enterprise)
    umbrella_zip = DATA_ENG_DIR / "cisco_umbrella_top1m.zip"
    download_file_stream("http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip", umbrella_zip)

    # 5. Hugging Face ealvaradob/phishing-dataset (Curated Malicious)
    hf_target = DATA_ENG_DIR / "hf_ealvaradob"
    if not hf_target.exists():
        logger.info("Streaming ealvaradob/phishing-dataset from Hugging Face Hub...")
        try:
            ds = load_dataset("ealvaradob/phishing-dataset", split="train")
            ds.save_to_disk(str(hf_target))
            logger.info(f"Saved ealvaradob dataset ({len(ds)} rows) to disk.")
        except Exception as e:
            logger.error(f"Failed to fetch ealvaradob/phishing-dataset: {str(e)}")


def download_multilingual_feeds():
    """Ingests Multilingual malicious and benign datasets."""
    logger.info("=== Starting Multilingual Feed Ingestion ===")

    # 1. CERT Polska Malicious Domains Feed
    cert_pl_target = DATA_MULTI_DIR / "cert_pl_domains.txt"
    download_file_stream("https://hole.cert.pl/domains/domains.txt", cert_pl_target)

    # 2. URLhaus Recent Malicious Feed
    urlhaus_target = DATA_MULTI_DIR / "urlhaus_recent.csv"
    download_file_stream("https://urlhaus.abuse.ch/downloads/csv_recent/", urlhaus_target)

    # 3. JPCERT/CC Phishing URLs (Japan / East Asia)
    # Downloads verified Japanese phishing feeds from JPCERT GitHub repository
    jpcert_target = DATA_MULTI_DIR / "jpcert_feed.txt"
    jpcert_url = "https://raw.githubusercontent.com/JPCERTCC/phishurl-list/master/2024/202410.csv"
    download_file_stream(jpcert_url, jpcert_target)

    # 4. mC4 Multilingual URLs (Benign stream across 108 languages)
    mc4_target_file = DATA_MULTI_DIR / "mc4_sample_urls.txt"
    if not mc4_target_file.exists():
        logger.info("Extracting non-English URLs from mC4 stream...")
        try:
            # Stream without loading full dataset to respect 16 GB RAM
            sample_languages = ["ja", "de", "fr", "es", "ru", "zh", "ar", "pl"]
            collected_urls: List[str] = []
            for lang in sample_languages:
                logger.info(f"Streaming 25,000 URLs for language: {lang}")
                stream_ds = load_dataset("mc4", languages=[lang], split="train", streaming=True)
                count = 0
                for item in stream_ds:
                    url = item.get("url")
                    if url:
                        collected_urls.append(url)
                        count += 1
                    if count >= 25000:
                        break

            with open(mc4_target_file, "w", encoding="utf-8") as f:
                for u in collected_urls:
                    f.write(u + "\n")
            logger.info(f"Saved {len(collected_urls)} multilingual benign URLs to {mc4_target_file}.")
        except Exception as e:
            logger.error(f"Error streaming mC4: {str(e)}")


def main():
    logger.info("Initializing Lightning AI Storage Architecture...")
    logger.info(f"Root Directory: {BASE_DIR}")
    
    # Phase 1: Models
    download_laya_models()

    # Phase 2: English Feeds
    download_english_feeds()

    # Phase 3: Multilingual Feeds
    download_multilingual_feeds()

    logger.info("=== Full Model & Dataset Ingestion Complete ===")
    logger.info(f"Models directory: {MODEL_DIR}")
    logger.info(f"English data directory: {DATA_ENG_DIR}")
    logger.info(f"Multilingual data directory: {DATA_MULTI_DIR}")


if __name__ == "__main__":
    main()
