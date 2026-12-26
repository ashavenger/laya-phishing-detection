"""modal_train_h100.py - High-Throughput 4x NVIDIA H100 Distributed Runner on Modal.

Trains ModernBERT-Large across the 498,255 PhreshPhish dataset in ~9 minutes.
Billed per-second on Modal (~$2.47 total).
"""
import os
import shutil
import subprocess
from pathlib import Path
import modal

app = modal.App("laya-phreshphish-4xh100")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NCCL_DEBUG": "WARN",
        "PYTHONUNBUFFERED": "1",
    })
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.45.0",
        "pandas>=2.0.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "tldextract>=5.1.0",
        "safetensors>=0.4.0",
        "accelerate>=0.30.0",
        "huggingface_hub>=0.25.0",
    )
    .add_local_dir(
        "laya_v3",
        remote_path="/root/laya_v3",
        ignore=["*.rar", "*.pdf", "*.typ", "*.bib", "cache/*", "__pycache__/*"],
    )
)

volume = modal.Volume.from_name("laya-phreshphish-weights", create_if_missing=True)


@app.function(
    gpu="H100:4",
    image=image,
    volumes={"/weights": volume},
    timeout=1800,  # 30-minute ceiling: job finishes in ~9 mins
)
def launch_4xh100_training():
    import sys
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, snapshot_download

    work_dir = Path("/root/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/weights/laya_phreshphish_h100")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  LAUNCHING DISTRIBUTED 4x NVIDIA H100 (80GB SXM5) DDP CLUSTER")
    print("=" * 80)

    # 1. High-Speed Multi-Threaded Column Projection from Hugging Face
    train_parquet_path = work_dir / "phreshphish_train.parquet"
    test_parquet_path = work_dir / "phreshphish_test.parquet"

    if not train_parquet_path.exists():
        print("[1/4] Extracting PhreshPhish URL + Label across 56 chunks via HfFileSystem (zero HTML overhead)...")
        fs = HfFileSystem()

        def fetch_chunk(path):
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                return pf.read(columns=["url", "label"]).to_pandas()

        train_paths = [f"datasets/phreshphish/phreshphish/data/train-{i:03d}.parquet" for i in range(56)]
        with ThreadPoolExecutor(max_workers=16) as ex:
            dfs_tr = list(ex.map(fetch_chunk, train_paths))
        df_train = pd.concat(dfs_tr, ignore_index=True)
        # Convert label string 'phish'/'benign' to integer 1/0
        df_train["label"] = (df_train["label"] == "phish").astype(int)
        df_train.to_parquet(train_parquet_path, index=False, compression="snappy")
        print(f"      Saved {len(df_train):,} train samples ({train_parquet_path.stat().st_size / 1e6:.1f} MB) in ~30s.")

    if not test_parquet_path.exists():
        print("[2/4] Extracting PhreshPhish Test Split (21 chunks)...")
        fs = HfFileSystem()

        def fetch_test_chunk(path):
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                return pf.read(columns=["url", "label"]).to_pandas()

        test_paths = [f"datasets/phreshphish/phreshphish/data/test-{i:03d}.parquet" for i in range(21)]
        with ThreadPoolExecutor(max_workers=16) as ex:
            dfs_te = list(ex.map(fetch_test_chunk, test_paths))
        df_test = pd.concat(dfs_te, ignore_index=True)
        df_test["label"] = (df_test["label"] == "phish").astype(int)
        df_test.to_parquet(test_parquet_path, index=False, compression="snappy")
        print(f"      Saved {len(df_test):,} test samples ({test_parquet_path.stat().st_size / 1e6:.1f} MB).")

    # 2. Download Base Architecture Snapshot
    print("\n[3/4] Downloading base ModernBERT snapshot from Hugging Face...")
    base_dir = snapshot_download(
        "convaiinnovations/laya",
        allow_patterns=["encoder/*", "tokenizer/*", "model.safetensors"],
    )

    # 3. Launch PyTorch Distributed Data Parallel via torchrun
    print("\n[4/4] Executing torchrun with 4 worker processes across 4x NVIDIA H100...")
    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "--master_port=29500",
        "/root/laya_v3/train_ddp.py",
        f"--train-data={train_parquet_path}",
        f"--test-data={test_parquet_path}",
        f"--base-dir={base_dir}",
        f"--out-dir={out_dir}",
        "--batch-size=64",
        "--epochs=1",
        "--lr-backbone=1.5e-5",
        "--lr-head=5.0e-5",
        "--cons-lam=0.5",
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/laya_v3:" + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    for line in iter(proc.stdout.readline, ""):
        print(line, end="")

    proc.stdout.close()
    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"torchrun exited with non-zero status code: {return_code}")

    volume.commit()
    print("\n[SUCCESS] 4x H100 Distributed Training Completed. Weights committed to Modal Volume: laya-phreshphish-weights.")
    return {"status": "SUCCESS", "volume": "laya-phreshphish-weights", "model_path": str(out_dir / "best_laya_phreshphish_h100.pt")}


@app.local_entrypoint()
def main():
    print("Connecting to Modal Cloud Infrastructure...")
    res = launch_4xh100_training.remote()
    print("Result:", res)
