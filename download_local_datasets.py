"""
Local Dataset Ingestion Script
Target Directory: A:/New folder (2)/url.pdf/data/raw/
Downloads all English and Multilingual threat and benign feeds locally.
"""

import sys
import gzip
import shutil
import logging
from pathlib import Path
import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("LocalIngestion")

BASE_DIR = Path("A:/New folder (2)/url.pdf/data/raw").resolve()
DATA_ENG_DIR = BASE_DIR / "english"
DATA_MULTI_DIR = BASE_DIR / "multilingual"

for directory in [DATA_ENG_DIR, DATA_MULTI_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def download_stream(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> bool:
    try:
        logger.info(f"Downloading from {url} -> {dest_path.name}")
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ThreatResearch/1.0"}
        response = requests.get(url, stream=True, headers=headers, timeout=90)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        with open(dest_path, "wb") as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        logger.info(f"Saved: {dest_path.name} ({dest_path.stat().st_size / (1024*1024):.2f} MB)")
        return True
    except Exception as e:
        logger.error(f"Error downloading {url}: {e}")
        return False


def main():
    logger.info("=== Starting Local Dataset Downloads ===")

    # --- 1. ENGLISH FEEDS ---
    # OpenPhish
    openphish_file = DATA_ENG_DIR / "openphish_live.txt"
    if not openphish_file.exists():
        download_stream("https://openphish.com/feed.txt", openphish_file)

    # PhishTank
    phishtank_csv = DATA_ENG_DIR / "phishtank_valid.csv"
    phishtank_gz = DATA_ENG_DIR / "phishtank_valid.csv.gz"
    if not phishtank_csv.exists():
        if download_stream("http://data.phishtank.com/data/online-valid.csv.gz", phishtank_gz):
            logger.info("Decompressing PhishTank archive...")
            with gzip.open(phishtank_gz, "rb") as f_in, open(phishtank_csv, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            phishtank_gz.unlink(missing_ok=True)

    # Tranco Top 1M
    tranco_zip = DATA_ENG_DIR / "tranco_top1m.csv.zip"
    if not tranco_zip.exists():
        download_stream("https://tranco-list.eu/top-1m.csv.zip", tranco_zip)

    # Cisco Umbrella Top 1M
    umbrella_zip = DATA_ENG_DIR / "cisco_umbrella_top1m.zip"
    if not umbrella_zip.exists():
        download_stream("http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip", umbrella_zip)

    # --- 2. MULTILINGUAL FEEDS ---
    # CERT Polska
    cert_pl_file = DATA_MULTI_DIR / "cert_pl_domains.txt"
    if not cert_pl_file.exists():
        download_stream("https://hole.cert.pl/domains/domains.txt", cert_pl_file)

    # URLhaus
    urlhaus_file = DATA_MULTI_DIR / "urlhaus_recent.csv"
    if not urlhaus_file.exists():
        download_stream("https://urlhaus.abuse.ch/downloads/csv_recent/", urlhaus_file)

    # JPCERT/CC (Japan)
    jpcert_file = DATA_MULTI_DIR / "jpcert_feed.txt"
    if not jpcert_file.exists():
        download_stream("https://raw.githubusercontent.com/JPCERTCC/phishurl-list/master/2024/202410.csv", jpcert_file)

    logger.info("=== All Local Downloads Finished ===")


if __name__ == "__main__":
    main()
