"""
================================================================================
STANDALONE LAYA INFERENCE & EVALUATION BENCHMARK ENGINE
================================================================================
Features:
  1. Single URL Predictor: Classifies any raw URL in ~30ms with calibrated probabilities.
  2. Full Dataset Evaluator: Benchmarks accuracy, recall, and false positive rate on test set.
  3. Uses fine-tuned weights from best_laya_model.safetensors / best_laya_model.pt.
================================================================================
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file
import pandas as pd


# 1. Architecture Definition
class DecisionModel(nn.Module):
    def __init__(self, encoder: Any, head_layers: int = 2, n_act: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder: Any = encoder
        cfg = getattr(encoder, "config", None)
        d: int = int(getattr(cfg, "hidden_size", 1024) if cfg is not None else 1024)
        nhead: int = max(1, d // 64)

        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer_lin1 = nn.Linear(d, d)
        self.scorer_act = nn.GELU()
        self.scorer_lin2 = nn.Linear(d, 1)
        self.register_buffer("temperature", torch.ones(3))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                marker_pos: torch.Tensor, marker_mask: torch.Tensor, qtype: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            h = self.head(h, src_key_padding_mask=~attention_mask.bool())
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        m = self.scorer_norm(m)
        m = self.scorer_act(self.scorer_lin1(m))
        logits = self.scorer_lin2(m).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)


def build_prompt_sequence(tok: Any, url: str, order: List[int], max_len: int = 512, head_max_len: int = 192):
    opts = ["legitimate", "phishing"]
    head_text = "choice question: Is this URL legitimate or phishing?"
    head_ids = tok(head_text, add_special_tokens=False)["input_ids"]

    opt_ids = []
    for i in order:
        opt_tokens = tok(" " + opts[i], add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        opt_ids.append([tok.mask_token_id] + opt_tokens)

    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)

    room = max(0, max_len - len(ids) - 1)
    clean_url = url.replace(tok.mask_token, " ")
    url_tokens = tok(clean_url, add_special_tokens=False)["input_ids"][:room]
    ids = ids + url_tokens + [tok.sep_token_id]
    return ids[:max_len], markers


def collate_single(ids: List[int], markers: List[int], pad_id: int):
    seq_len = len(ids)
    input_ids = torch.tensor([ids], dtype=torch.long)
    att_mask = torch.ones((1, seq_len), dtype=torch.long)
    mpos = torch.tensor([markers], dtype=torch.long)
    mmask = torch.ones((1, 2), dtype=torch.bool)
    qtype = torch.zeros((1,), dtype=torch.long)
    return input_ids, att_mask, mpos, mmask, qtype


class LayaPredictor:
    def __init__(self, checkpoint_dir: str = "./laya_v2_output", base_model_dir: str = "laya_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = Path(checkpoint_dir)

        # 1. Locate Base Model Config & Tokenizer
        base_path = Path(base_model_dir)
        if not (base_path / "model.safetensors").exists():
            for c in [Path("A:/New folder (2)/laya_model"), Path("./artifacts_phishing/models/laya")]:
                if c.exists() and (c / "model.safetensors").exists():
                    base_path = c
                    break
            else:
                hf_cache = Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
                if hf_cache.exists():
                    snaps = [p for p in hf_cache.glob("*") if (p / "model.safetensors").exists()]
                    if snaps: base_path = snaps[0]

        tok_path = base_path / "tokenizer" if (base_path / "tokenizer").exists() else base_path
        self.tok = AutoTokenizer.from_pretrained(str(tok_path))

        enc_dir = str(base_path / "encoder" if (base_path / "encoder").exists() else base_path)
        ecfg = AutoConfig.from_pretrained(enc_dir)
        encoder = AutoModel.from_config(ecfg)
        self.model = DecisionModel(encoder, head_layers=2)

        # 2. Load Fine-Tuned Weights
        st_file = ckpt_path / "best_laya_model.safetensors"
        pt_file = ckpt_path / "best_laya_model.pt"

        self.temperature = 3.208  # Default calibrated temp from training
        if st_file.exists():
            print(f"Loading weights from safetensors: {st_file.resolve()}")
            weights = load_file(str(st_file))
            self.model.load_state_dict(weights, strict=False)
        elif pt_file.exists():
            print(f"Loading weights from pt checkpoint: {pt_file.resolve()}")
            ckpt = torch.load(str(pt_file), map_location="cpu")
            self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
            self.temperature = ckpt.get("temperature", 3.208)
        else:
            raise FileNotFoundError(f"No fine-tuned model found in {ckpt_path.resolve()}")

        self.model.to(self.device)
        self.model.eval()
        print(f"Model ready on {self.device.type.upper()} | Calibrated Temperature: T={self.temperature:.3f}\n")

    @torch.no_grad()
    def predict_url(self, url: str) -> Dict[str, Any]:
        """Runs symmetrized inference on a single URL."""
        t0 = time.time()
        # Order A: [legit, phish] -> phish at idx 1
        ids_a, m_a = build_prompt_sequence(self.tok, url, order=[0, 1])
        b_a = collate_single(ids_a, m_a, self.tok.pad_token_id)
        out_a = self.model(*(x.to(self.device) for x in b_a))
        p_a = torch.softmax(out_a / self.temperature, -1)[0, 1].item()

        # Order B: [phish, legit] -> phish at idx 0
        ids_b, m_b = build_prompt_sequence(self.tok, url, order=[1, 0])
        b_b = collate_single(ids_b, m_b, self.tok.pad_token_id)
        out_b = self.model(*(x.to(self.device) for x in b_b))
        p_b = torch.softmax(out_b / self.temperature, -1)[0, 0].item()

        p_phish = (p_a + p_b) / 2.0
        p_legit = 1.0 - p_phish
        gap = abs(p_a - p_b)
        elapsed_ms = (time.time() - t0) * 1000.0

        label = "PHISHING" if p_phish > 0.50 else "LEGITIMATE"
        confidence = max(p_phish, p_legit) * 100.0

        return {
            "url": url,
            "prediction": label,
            "confidence": f"{confidence:.1f}%",
            "p_phishing": p_phish,
            "p_legitimate": p_legit,
            "position_gap": f"{gap * 100.0:.2f}%",
            "latency_ms": f"{elapsed_ms:.1f}ms"
        }

    @torch.no_grad()
    def evaluate_test_dataset(self, test_path: str = "", max_samples: int = 1000):
        records = []
        p = Path(test_path) if test_path else None
        
        # Check candidate locations
        if not p or not p.exists():
            candidates = [
                Path("data/processed/english_test.parquet"),
                Path("A:/New folder (2)/url.pdf/data/processed/english_test.parquet"),
                Path("./artifacts_phishing/data/processed/english_test.parquet")
            ]
            for c in candidates:
                if c.exists():
                    p = c
                    break

        if p and p.exists():
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            records = df.to_dict(orient="records")[:max_samples]
            print(f"Evaluating {len(records)} test samples from {p.resolve()}...")
        else:
            print("Local parquet file not found. Streaming live verified threat feeds for benchmark...")
            import urllib.request, csv, zipfile, io
            phish_urls, benign_urls = [], []
            try:
                req = urllib.request.Request("https://urlhaus.abuse.ch/downloads/csv_recent/", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    lines = [l.decode("utf-8", errors="ignore") for l in resp.readlines() if not l.startswith(b"#")]
                    for row in csv.reader(lines):
                        if len(row) > 2 and row[2].startswith("http"): phish_urls.append(row[2].strip())
            except Exception as e:
                print(f"URLhaus notice: {e}")

            try:
                req = urllib.request.Request("https://tranco-list.eu/top-1m.csv.zip", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    z = zipfile.ZipFile(io.BytesIO(resp.read()))
                    f = z.open(z.namelist()[0])
                    for line in f.readlines()[:50000]:
                        parts = line.decode("utf-8", errors="ignore").strip().split(",")
                        if len(parts) > 1: benign_urls.append(f"https://{parts[1].strip()}/")
            except Exception as e:
                print(f"Tranco notice: {e}")

            half = max_samples // 2
            phish_urls = list(dict.fromkeys(phish_urls))[:half]
            benign_urls = list(dict.fromkeys(benign_urls))[:half]
            for u in phish_urls: records.append({"url": u, "label": 1})
            for u in benign_urls: records.append({"url": u, "label": 0})
            print(f"Constructed benchmark split: {len(phish_urls)} Phishing + {len(benign_urls)} Benign URLs.")
        for r in records:
            url = str(r["url"])
            true_label = int(r["label"])  # 1 = Phish, 0 = Benign
            pred = self.predict_url(url)
            pred_label = 1 if pred["p_phishing"] > 0.50 else 0

            is_c = (pred_label == true_label)
            if is_c: correct += 1
            if true_label == 1:
                p_total += 1
                if is_c: p_correct += 1
            else:
                b_total += 1
                if is_c: b_correct += 1

        total = len(records)
        acc = (correct / total) * 100.0 if total > 0 else 0
        recall = (p_correct / p_total) * 100.0 if p_total > 0 else 0
        b_acc = (b_correct / b_total) * 100.0 if b_total > 0 else 0
        fpr = 100.0 - b_acc

        print("\n" + "=" * 60)
        print("TEST DATASET BENCHMARK RESULTS")
        print("=" * 60)
        print(f"Total Evaluated     : {total:,}")
        print(f"Overall Accuracy    : {acc:.2f}%")
        print(f"Phishing Recall     : {recall:.2f}% ({p_correct}/{p_total})")
        print(f"Benign Accuracy     : {b_acc:.2f}% ({b_correct}/{b_total})")
        print(f"False Positive Rate : {fpr:.2f}%")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Laya Phishing Detection Inference")
    parser.add_argument("--checkpoint_dir", type=str, default="./laya_v2_output", help="Directory with fine-tuned model")
    parser.add_argument("--url", type=str, default="", help="Single URL to test")
    parser.add_argument("--eval_data", type=str, default="", help="Path to parquet or csv to benchmark accuracy")
    parser.add_argument("--max_eval", type=int, default=1000, help="Max test samples to evaluate")
    args = parser.parse_args()

    engine = LayaPredictor(checkpoint_dir=args.checkpoint_dir)

    if args.url:
        res = engine.predict_url(args.url)
        print(json.dumps(res, indent=2))
    elif args.eval_data:
        engine.evaluate_test_dataset(args.eval_data, max_samples=args.max_eval)
    else:
        # Default interactive test with standard sample URLs
        samples = [
            "https://www.google.com/",
            "https://github.com/login",
            "https://allegro.98210g0o89.click/login.php",
            "http://security-server-stat-izjw.bolt.host/verify-account",
            "https://www.wikipedia.org/"
        ]
        print("Running quick sample inference on 5 test URLs:\n")
        for u in samples:
            res = engine.predict_url(u)
            status = "[ALERT PHISHING]" if res["prediction"] == "PHISHING" else "[SAFE BENIGN]"
            print(f"{status:16s} | Conf: {res['confidence']:6s} | P(Phish): {res['p_phishing']:.3f} | Latency: {res['latency_ms']} | URL: {u}")


if __name__ == "__main__":
    main()
