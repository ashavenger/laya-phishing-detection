"""modal_train.py - Modal Cloud GPU Runner for Laya V3 (NVIDIA L40S).

To launch on Modal:
  modal run laya_v3/modal_train.py
"""
import os
import shutil
from pathlib import Path
import modal

app = modal.App("laya-v3-retrain")

# Container image with PyTorch, Transformers, Accelerate, and scientific stack
image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .pip_install(
        "torch>=2.2.0",
        "transformers>=4.40.0",
        "pandas>=2.0.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "tldextract>=5.1.0",
        "safetensors>=0.4.0",
        "accelerate>=0.28.0",
        "huggingface_hub>=0.23.0",
    )
    .add_local_dir(
        "laya_v3",
        remote_path="/root/laya_v3",
        ignore=["*.rar", "*.parquet", "*.pdf", "*.typ", "*.bib", "cache/*", "__pycache__/*"],
    )
)

volume = modal.Volume.from_name("laya-v3-weights", create_if_missing=True)


@app.function(
    gpu="L40S",
    image=image,
    volumes={"/weights": volume},
    timeout=18000,  # 5-hour ceiling: prevents premature cutoffs
)
def remote_train(
    train_parquet_bytes: bytes,
    val_parquet_bytes: bytes,
    epochs: int = 1,
    batch_size: int = 64,
    grad_accum: int = 2,
    grad_ckpt: bool = True,
):
    import sys
    work_dir = Path("/root/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(work_dir)

    train_p = work_dir / "english_train_v3.parquet"
    train_p.write_bytes(train_parquet_bytes)

    val_p = work_dir / "english_val_v3.parquet"
    val_p.write_bytes(val_parquet_bytes)

    # Download base ModernBERT snapshot on the cloud instance
    from huggingface_hub import snapshot_download
    print("Downloading base ModernBERT snapshot from Hugging Face...")
    base_dir = snapshot_download(
        "convaiinnovations/laya",
        allow_patterns=["encoder/*", "tokenizer/*", "model.safetensors"],
    )

    # Import train_v3 from mounted /root/laya_v3
    sys.path.append("/root/laya_v3")
    import train_v3 as tr

    out_dir = Path("/weights/laya_v3_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr.train(
        train_parquet=str(train_p),
        val_parquet=str(val_p),
        out_dir=str(out_dir),
        base_dir=base_dir,
        warmstart_path=None,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        grad_ckpt=grad_ckpt,
        lr_backbone=1.0e-5,
        lr_head=4.0e-5,
        cons_lam=0.5,
        seed=13,
        device_str="cuda",
    )

    volume.commit()
    print("Training finished. Checkpoints committed to Modal Volume: laya-v3-weights.")


@app.local_entrypoint()
def main(
    epochs: int = 1,
    batch_size: int = 64,
    grad_accum: int = 2,
    grad_ckpt: bool = True,
):
    train_file = Path("laya_v3/english_train_v3.parquet")
    val_file = Path("laya_v3/english_val_v3.parquet")

    print(f"Reading {train_file} ({train_file.stat().st_size / 1e6:.1f} MB)...")
    train_bytes = train_file.read_bytes()

    print(f"Reading {val_file} ({val_file.stat().st_size / 1e6:.1f} MB)...")
    val_bytes = val_file.read_bytes()

    print(
        f"Dispatching training job to Modal (GPU: L40S, epochs={epochs}, batch_size={batch_size}, grad_accum={grad_accum}, grad_ckpt={grad_ckpt}, effective_batch={batch_size * grad_accum})..."
    )
    remote_train.remote(
        train_parquet_bytes=train_bytes,
        val_parquet_bytes=val_bytes,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        grad_ckpt=grad_ckpt,
    )
