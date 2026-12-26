"""collect_benign_paths.py - Collect REAL deep benign URLs for domain-disjoint ML splits.

Example usage:
  python collect_benign_paths.py \
      --seed-files train=data/processed/english_train.parquet \
                   val=data/processed/english_val.parquet \
                   test=data/processed/english_test.parquet \
      --out out/benign_deep.parquet --cache out/cache --urls-per-domain 6 \
      --sources sitemap,wayback,cdx \
      --per-split train=30000,val=5000,test=5000 --workers 12 \
      --user-agent "LayaDatasetBuilder/0.2 (research; contact: you@example.com)"

Sources (in recommended order, no HTML pages downloaded):
  sitemap  robots.txt -> Sitemap: lines -> <loc> entries (parallel across domain hosts)
  wayback  Internet Archive CDX API with server-side urlkey deduplication (single request)
  cdx      Common Crawl CDX index (latest 2 crawls from collinfo.json, single request)
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import threading
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import pandas as pd
import urlprep as up

BINARY_EXT = {
    "jpg", "jpeg", "png", "gif", "webp", "avif", "svg", "ico", "bmp", "tiff",
    "css", "js", "mjs", "json", "xml", "pdf", "zip", "gz", "tgz", "bz2", "xz", "7z", "rar", "tar",
    "mp4", "mp3", "m4a", "wav", "ogg", "webm", "avi", "mov", "mkv", "flv",
    "woff", "woff2", "ttf", "otf", "eot",
    "exe", "dmg", "apk", "msi", "iso", "bin", "deb", "rpm",
    "doc", "docx", "xls", "xlsx", "ppt", "pptx", "csv", "parquet",
    "map", "rss", "atom", "wasm",
}
_EMAIL = re.compile(r"[\w.+-]+(?:@|%40)[\w-]+\.[\w.-]+")
_SECRET_KEY = re.compile(
    r"(?i)(?:^|[?&;])(password|passwd|pwd|access_token|refresh_token|api_?key|secret|token|session_?id|jwt|auth|code)="
)
_LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S | re.I)
_CDATA = re.compile(r"^<!\[CDATA\[(.*?)\]\]>$", re.S)
_HEX_OR_UUID = re.compile(
    r"^(?:[0-9a-fA-F]{8,}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$"
)

CC_COLLINFO = "https://index.commoncrawl.org/collinfo.json"
WB_CDX_API = "https://web.archive.org/cdx/search/cdx"


# ----------------------------------------------------------------------- HTTP
class Http:
    """Thread-safe requests wrapper with per-host spacing, bounded streaming reads, and backoff."""

    def __init__(
        self,
        user_agent: str,
        timeout: float = 15.0,
        cc_delay: float = 0.5,
        wb_delay: float = 0.35,
        site_delay: float = 0.3,
        pool_maxsize: int = 64,
    ):
        import requests
        from requests.adapters import HTTPAdapter

        self.s = requests.Session()
        self.s.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        })
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        self.s.mount("https://", adapter)
        self.s.mount("http://", adapter)

        self.timeout = timeout
        self.delays = {"cc": cc_delay, "wb": wb_delay, "site": site_delay}
        self._lock = threading.Lock()
        self._last: Dict[str, float] = {}

    def _wait(self, host: str, delay: float) -> None:
        if delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            nxt = max(now, self._last.get(host, 0.0) + delay)
            self._last[host] = nxt
            if len(self._last) > 8192:
                cutoff = now - 120.0
                self._last = {h: t for h, t in self._last.items() if t > cutoff}
        if nxt > now:
            time.sleep(nxt - now)

    def get(
        self,
        url: str,
        params=None,
        kind: str = "site",
        max_bytes: int = 8_000_000,
        retries: int = 3,
    ) -> Optional[bytes]:
        host = urlsplit(url).netloc.lower()
        if not host:
            return None
        delay = self.delays.get(kind, self.delays["site"])
        for attempt in range(retries):
            self._wait(host, delay)
            try:
                with self.s.get(url, params=params, timeout=self.timeout, stream=True) as r:
                    if r.status_code in (429, 500, 502, 503, 504):
                        retry_after = r.headers.get("Retry-After")
                        wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (2 ** attempt * 1.5)
                        time.sleep(min(25.0, max(1.0, wait_s)))
                        continue
                    if r.status_code != 200:
                        return None
                    chunks: List[bytes] = []
                    total = 0
                    for chunk in r.iter_content(65536):
                        if not chunk:
                            continue
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= max_bytes:
                            break
                    return b"".join(chunks)[:max_bytes]
            except Exception:
                if attempt + 1 < retries:
                    time.sleep(min(10.0, 1.5 ** attempt))
        return None


def _maybe_gunzip(data: bytes, limit: int = 32_000_000) -> bytes:
    """Decompress gzipped bytes safely, salvaging already-decoded chunks on truncated streams."""
    if len(data) < 2 or data[:2] != b"\x1f\x8b":
        return data
    dobj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out: List[bytes] = []
    total = 0
    mv = memoryview(data)
    step = 262_144
    for offset in range(0, len(mv), step):
        try:
            piece = dobj.decompress(mv[offset : offset + step], max(0, limit - total))
            if piece:
                out.append(piece)
                total += len(piece)
            if total >= limit:
                break
        except zlib.error:
            break
    return b"".join(out)


# -------------------------------------------------------------- source: sitemap
def parse_locs(text: str) -> List[str]:
    out: List[str] = []
    for m in _LOC.findall(text):
        cleaned = _CDATA.sub(r"\1", m.strip())
        if cleaned:
            out.append(html.unescape(cleaned.strip()))
    return out


def parse_robots_sitemaps(text: str) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("sitemap:"):
            u = s.split(":", 1)[1].strip()
            if u.startswith(("http://", "https://")):
                out.append(u)
    return out


def sitemap_urls(http: Http, domain: str, rng: random.Random, want: int, max_fetches: int = 6) -> List[str]:
    robots = None
    for host in (domain, "www." + domain):
        robots = http.get(f"https://{host}/robots.txt", kind="site", max_bytes=512_000, retries=2)
        if robots:
            break
    maps = parse_robots_sitemaps(robots.decode("utf-8", "replace")) if robots else []
    if not maps:
        maps = [f"https://{domain}/sitemap.xml", f"https://www.{domain}/sitemap.xml"]

    urls: List[str] = []
    fetched = 0
    seen_maps = set()
    queue = list(maps)
    target_pool = max(120, want * 30)

    while queue and fetched < max_fetches and len(urls) < target_pool:
        sm = queue.pop(0)
        if sm in seen_maps:
            continue
        seen_maps.add(sm)
        data = http.get(sm, kind="site")
        fetched += 1
        if not data:
            continue
        text = _maybe_gunzip(data).decode("utf-8", "replace")
        locs = parse_locs(text)
        if not locs:
            continue
        if "<sitemapindex" in text[:4096].lower():
            rng.shuffle(locs)
            for child in locs[:3]:
                if child not in seen_maps:
                    queue.append(child)
        else:
            rng.shuffle(locs)
            urls.extend(locs[:target_pool])
    return urls


# -------------------------------------------------------------- source: wayback
def wayback_urls(http: Http, domain: str, want: int) -> List[str]:
    """Single-request Internet Archive Wayback CDX lookup with server-side urlkey collapse."""
    params = [
        ("url", f"*.{domain}/*"),
        ("output", "json"),
        ("fl", "original"),
        ("filter", "statuscode:200"),
        ("filter", "mimetype:text/html"),
        ("collapse", "urlkey"),
        ("limit", str(max(200, want * 35))),
    ]
    r = http.get(WB_CDX_API, params=params, kind="wb", retries=2)
    if not r:
        return []
    try:
        rows = json.loads(r.decode("utf-8", "replace"))
        if not isinstance(rows, list) or len(rows) <= 1:
            return []
        return [row[0] for row in rows[1:] if isinstance(row, list) and row]
    except Exception:
        return []


# ------------------------------------------------------------------- source: cdx
def cc_latest_apis(http: Http, top_n: int = 2) -> List[str]:
    data = http.get(CC_COLLINFO, kind="cc")
    if not data:
        return []
    try:
        entries = json.loads(data.decode("utf-8", "replace"))
        return [e["cdx-api"] for e in entries[:top_n] if isinstance(e, dict) and "cdx-api" in e]
    except Exception:
        return []


def cdx_urls(http: Http, apis: Sequence[str], domain: str, want: int) -> List[str]:
    """Single-request Common Crawl CDX lookup across the newest crawl index(es)."""
    urls: List[str] = []
    limit = max(200, want * 40)
    for api in apis:
        params = {
            "url": domain,
            "matchType": "domain",
            "output": "json",
            "page": 0,
            "limit": limit,
            "fl": "url",
            "filter": ["=status:200", "=mime-detected:text/html"],
        }
        r = http.get(api, params=params, kind="cc", retries=2)
        if not r:
            continue
        for line in r.decode("utf-8", "replace").splitlines():
            try:
                u = json.loads(line).get("url")
                if u:
                    urls.append(u)
            except Exception:
                continue
        if len(urls) >= want * 5:
            break
    return urls


# ----------------------------------------------------------------- selection
def template_key(c: up.CanonURL) -> str:
    segs: List[str] = []
    for s in (x for x in c.path.split("/") if x):
        if _HEX_OR_UUID.fullmatch(s):
            segs.append("h")
        else:
            s_norm = re.sub(r"\d+", "0", s)
            segs.append(s_norm if len(s_norm) <= 24 else "L")
    qk = sorted({k.split("=", 1)[0] for k in c.query.split("&") if k})
    return "/".join(segs[:6]) + "?" + ",".join(qk[:6])


def acceptable(raw: str, domain: str, max_url_len: int = 250) -> Optional[up.CanonURL]:
    try:
        c = up.canonicalize(raw)
    except Exception:
        return None
    if not c.is_web or c.scheme not in ("http", "https") or c.is_ip or c.has_userinfo:
        return None
    if not (c.has_path or c.has_query):
        return None  # bare roots already exist in seed data
    if up.host_parts(c.host)[1] != domain:
        return None
    rendered = c.render()
    if len(rendered) > max_url_len:
        return None
    last = c.path.rstrip("/").rsplit("/", 1)[-1]
    if "." in last and last.rsplit(".", 1)[-1].lower() in BINARY_EXT:
        return None
    tail = c.path + ("?" + c.query if c.query else "")
    if _EMAIL.search(tail) or (c.query and _SECRET_KEY.search("?" + c.query)):
        return None  # never collect PII or authentication tokens
    return c


def select_urls(
    domain: str,
    candidates: Iterable[Tuple[str, str]],
    k: int,
    rng: random.Random,
    max_per_template: int = 2,
    max_url_len: int = 250,
) -> List[Tuple[str, str, str]]:
    """Return up to k (source, raw_url, template_key); canonical-deduped and template-diversified."""
    seen: set[str] = set()
    pool: List[Tuple[str, str, up.CanonURL]] = []
    for item in candidates:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            src, raw = str(item[0]), str(item[1])
        else:
            src, raw = "cand", str(item)
        c = acceptable(raw, domain, max_url_len=max_url_len)
        if c is None:
            continue
        key = c.render()
        if key in seen:
            continue
        seen.add(key)
        pool.append((src, raw, c))

    rng.shuffle(pool)
    per: Dict[str, int] = {}
    out: List[Tuple[str, str, str]] = []
    for src, raw, c in pool:
        t = template_key(c)
        if per.get(t, 0) >= max_per_template:
            continue
        per[t] = per.get(t, 0) + 1
        out.append((src, raw, t))
        if len(out) >= k:
            break
    return out


# -------------------------------------------------------------------- driver
def load_seeds(specs: Sequence[str]) -> Dict[str, str]:
    dom2split: Dict[str, str] = {}
    for spec in specs:
        split, sep, path = spec.partition("=")
        if not sep or not split or not path:
            raise ValueError(f"Invalid --seed-files spec {spec!r}; expected split=path.parquet")
        df = pd.read_parquet(path, columns=["label", "domain"])
        for d in df.loc[df["label"] == 0, "domain"].dropna().unique():
            d_str = str(d).strip().lower()
            if not d_str:
                continue
            if dom2split.setdefault(d_str, split) != split:
                raise ValueError(
                    f"domain {d_str!r} appears in both {dom2split[d_str]!r} and {split!r}: splits are not disjoint"
                )
    return dom2split


def pick_domains(dom2split: Dict[str, str], per_split: Dict[str, int], max_domains: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    by: Dict[str, List[str]] = {}
    for d, s in dom2split.items():
        by.setdefault(s, []).append(d)
    out: List[str] = []
    for s, ds in sorted(by.items()):
        ds = sorted(ds)
        rng.shuffle(ds)
        out.extend(ds[: per_split.get(s, len(ds))])
    rng.shuffle(out)
    return out[:max_domains] if max_domains > 0 else out


def prefill_from_hf(
    domains: Sequence[str],
    done: Dict[str, Dict],
    raw_path: Optional[Path],
    k: int,
    seed: int,
    max_rows: int,
    max_per_template: int = 2,
    max_url_len: int = 250,
    hf_dataset: str = "HuggingFaceFW/fineweb",
    hf_config: str = "sample-10BT",
) -> int:
    """Optional Stage-0 bulk pre-fill from Hugging Face FineWeb streaming Parquet shards."""
    if max_rows <= 0:
        return 0
    try:
        from datasets import load_dataset
    except ImportError:
        print("WARNING: 'datasets' package not installed; skipping --hf-prefill-rows")
        return 0

    needed = {d for d in domains if d not in done}
    if not needed:
        return 0

    print(f"[hf-prefill] streaming up to {max_rows:,} rows from {hf_dataset} ({hf_config}) for {len(needed):,} domains...")
    candidates_by_dom: Dict[str, List[Tuple[str, str]]] = {}
    completed: Dict[str, List[Tuple[str, str, str]]] = {}

    ds = load_dataset(hf_dataset, name=hf_config, split="train", streaming=True)
    for idx, row in enumerate(ds, 1):
        if idx > max_rows or not needed:
            break
        raw_url = row.get("url")
        if not raw_url or not isinstance(raw_url, str):
            continue
        try:
            host = urlsplit(raw_url).netloc.lower()
            if not host:
                continue
            reg_dom = up.host_parts(host)[1]
        except Exception:
            continue
        if reg_dom not in needed:
            continue

        c = acceptable(raw_url, reg_dom, max_url_len=max_url_len)
        if c is None:
            continue

        bucket = candidates_by_dom.setdefault(reg_dom, [])
        bucket.append(("fineweb", raw_url))
        if len(bucket) >= k:
            sel = select_urls(
                reg_dom,
                bucket,
                k,
                random.Random(f"{seed}:{reg_dom}:sel"),
                max_per_template=max_per_template,
                max_url_len=max_url_len,
            )
            if len(sel) >= k:
                completed[reg_dom] = sel
                needed.discard(reg_dom)
                candidates_by_dom.pop(reg_dom, None)

    if not completed:
        return 0

    fh = open(raw_path, "a", encoding="utf-8") if raw_path else None
    try:
        for d, sel in completed.items():
            rec = {"domain": d, "items": [[src, raw, tmpl] for src, raw, tmpl in sel]}
            done[d] = rec
            if fh:
                fh.write(json.dumps(rec) + "\n")
        if fh:
            fh.flush()
    finally:
        if fh:
            fh.close()
    print(f"[hf-prefill] completed {len(completed):,} domains with {k} URLs each")
    return len(completed)


def collect_domain(
    http: Http,
    domain: str,
    sources: Sequence[str],
    cc_apis: Sequence[str],
    k: int,
    seed: int,
    max_per_template: int = 2,
    max_url_len: int = 250,
) -> Dict:
    rng = random.Random(f"{seed}:{domain}")
    raw_candidates: List[Tuple[str, str]] = []
    selected: List[Tuple[str, str, str]] = []

    for src in sources:
        raws: List[str] = []
        if src == "sitemap":
            raws = sitemap_urls(http, domain, rng, k)
        elif src == "wayback":
            raws = wayback_urls(http, domain, k)
        elif src == "cdx" and cc_apis:
            raws = cdx_urls(http, cc_apis, domain, k)
        if raws:
            raw_candidates.extend((src, r) for r in raws)
            selected = select_urls(
                domain,
                raw_candidates,
                k,
                random.Random(f"{seed}:{domain}:sel"),
                max_per_template=max_per_template,
                max_url_len=max_url_len,
            )
            # Only stop querying fallback sources once we actually have k accepted, diverse URLs
            if len(selected) >= k:
                break

    return {"domain": domain, "items": [[src, raw, tmpl] for src, raw, tmpl in selected]}


def _extract_selected_from_cache_record(
    rec: Dict,
    domain: str,
    k: int,
    seed: int,
    max_per_template: int,
    max_url_len: int,
) -> List[Tuple[str, str, str]]:
    """Support both new 3-tuple cache records [src, raw, tmpl] and legacy 2-tuple [src, raw] records."""
    items = rec.get("items") or []
    if not items:
        return []
    first = items[0]
    if isinstance(first, (list, tuple)) and len(first) == 3:
        return [(str(x[0]), str(x[1]), str(x[2])) for x in items[:k]]
    candidates = [(str(x[0]), str(x[1])) for x in items if isinstance(x, (list, tuple)) and len(x) >= 2]
    return select_urls(
        domain,
        candidates,
        k,
        random.Random(f"{seed}:{domain}:sel"),
        max_per_template=max_per_template,
        max_url_len=max_url_len,
    )


def run(
    http: Http,
    dom2split: Dict[str, str],
    domains: List[str],
    sources: Sequence[str],
    k: int,
    seed: int,
    cache_dir: Optional[Path],
    workers: int,
    max_per_template: int = 2,
    max_url_len: int = 250,
    hf_prefill_rows: int = 0,
    log_every: int = 200,
) -> pd.DataFrame:
    cc_apis = cc_latest_apis(http, top_n=2) if "cdx" in sources else []
    if "cdx" in sources and not cc_apis:
        print("WARNING: could not read Common Crawl collinfo.json; cdx source disabled")

    done: Dict[str, Dict] = {}
    raw_path = cache_dir / "raw.jsonl" if cache_dir else None
    if raw_path and raw_path.exists():
        with open(raw_path, "r", encoding="utf-8") as fh_in:
            for line in fh_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if "domain" in r:
                        done[r["domain"]] = r
                except Exception:
                    continue
        print(f"[cache] loaded {len(done):,} previously processed domains from {raw_path}")

    if hf_prefill_rows > 0:
        prefill_from_hf(
            domains=domains,
            done=done,
            raw_path=raw_path,
            k=k,
            seed=seed,
            max_rows=hf_prefill_rows,
            max_per_template=max_per_template,
            max_url_len=max_url_len,
        )

    todo = [d for d in domains if d not in done]
    lock = threading.Lock()
    fh = open(raw_path, "a", encoding="utf-8") if raw_path else None
    t0 = time.monotonic()

    try:
        if todo:
            max_in_flight = max(workers * 4, 32)
            todo_iter = iter(todo)
            in_flight = set()
            completed_count = 0

            with ThreadPoolExecutor(max_workers=workers) as ex:
                for _ in range(min(max_in_flight, len(todo))):
                    d = next(todo_iter, None)
                    if d is not None:
                        in_flight.add(
                            ex.submit(
                                collect_domain,
                                http,
                                d,
                                sources,
                                cc_apis,
                                k,
                                seed,
                                max_per_template,
                                max_url_len,
                            )
                        )

                while in_flight:
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        r = fut.result()
                        completed_count += 1
                        with lock:
                            done[r["domain"]] = r
                            if fh:
                                fh.write(json.dumps(r) + "\n")
                                fh.flush()
                        if completed_count % log_every == 0 or completed_count == len(todo):
                            elapsed = max(0.001, time.monotonic() - t0)
                            rate = completed_count / elapsed
                            print(
                                f"[collect] {completed_count:,}/{len(todo):,} domains "
                                f"({rate:.1f} dom/s)"
                            )
                        nxt_d = next(todo_iter, None)
                        if nxt_d is not None:
                            in_flight.add(
                                ex.submit(
                                    collect_domain,
                                    http,
                                    nxt_d,
                                    sources,
                                    cc_apis,
                                    k,
                                    seed,
                                    max_per_template,
                                    max_url_len,
                                )
                            )
    finally:
        if fh:
            fh.close()

    rows: List[Dict] = []
    for d in domains:
        r = done.get(d)
        if not r:
            continue
        selected = _extract_selected_from_cache_record(
            r, d, k, seed, max_per_template=max_per_template, max_url_len=max_url_len
        )
        for src, raw, tmpl in selected:
            rows.append({
                "url": raw,
                "label": 0,
                "source": src,
                "domain": d,
                "split": dom2split[d],
                "template": tmpl,
            })
    return pd.DataFrame(rows, columns=["url", "label", "source", "domain", "split", "template"])


def report(df: pd.DataFrame, n_domains: int) -> None:
    if df.empty:
        print("no URLs collected")
        return
    feats = pd.DataFrame([up.url_features(u) for u in df["url"]])
    cov = df["domain"].nunique() / max(1, n_domains)
    print(f"\ncollected {len(df):,} URLs from {df['domain'].nunique():,}/{n_domains:,} domains ({cov:.1%} coverage)")
    print("\n--- Breakdown by Split and Source ---")
    print(df.groupby(["split", "source"]).size().to_string())
    cols = [c for c in ["has_query", "has_subdomain", "ext_php", "path_depth", "url_len"] if c in feats.columns]
    if cols:
        print("\n--- Structural URL Feature Summary ---")
        print(feats[cols].describe().loc[["mean", "50%", "max"]].round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect real deep benign URLs preserving domain-disjoint splits.")
    ap.add_argument("--seed-files", nargs="+", required=True, help="split=path.parquet (benign domains + their split)")
    ap.add_argument("--out", required=True, help="Output parquet path")
    ap.add_argument("--cache", default="out/cache", help="Directory for resumable raw.jsonl cache")
    ap.add_argument(
        "--sources",
        default="sitemap,wayback,cdx",
        help="Comma-separated sources in priority order (default: sitemap,wayback,cdx)",
    )
    ap.add_argument("--urls-per-domain", type=int, default=6)
    ap.add_argument("--max-per-template", type=int, default=2, help="Max URLs sharing the same path/query template")
    ap.add_argument("--max-url-len", type=int, default=250)
    ap.add_argument("--per-split", default="", help="e.g. train=30000,val=5000,test=5000")
    ap.add_argument("--max-domains", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cc-delay", type=float, default=0.5, help="Seconds between requests to index.commoncrawl.org")
    ap.add_argument("--wb-delay", type=float, default=0.35, help="Seconds between requests to web.archive.org")
    ap.add_argument("--site-delay", type=float, default=0.3, help="Seconds between requests to the same target host")
    ap.add_argument(
        "--hf-prefill-rows",
        type=int,
        default=0,
        help="Optional: stream N rows from HuggingFaceFW/fineweb before scraping (e.g. 1000000)",
    )
    ap.add_argument("--user-agent", default="LayaDatasetBuilder/0.2 (research; contact: SET-ME)")
    ap.add_argument("--tld-cache", default=None)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    if "SET-ME" in a.user_agent:
        print("WARNING: set --user-agent with a real contact address before launching a long run")
    if a.tld_cache:
        up.get_extractor(cache_dir=a.tld_cache)

    per = {k.strip(): int(v) for k, v in (x.split("=", 1) for x in a.per_split.split(",") if x.strip())}
    dom2split = load_seeds(a.seed_files)
    domains = pick_domains(dom2split, per, a.max_domains, a.seed)
    print(f"{len(domains):,} benign domains selected from {len(dom2split):,} seeds")

    cache = Path(a.cache) if a.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    sources = [s.strip().lower() for s in a.sources.split(",") if s.strip()]
    http = Http(
        a.user_agent,
        cc_delay=a.cc_delay,
        wb_delay=a.wb_delay,
        site_delay=a.site_delay,
        pool_maxsize=max(32, a.workers * 4),
    )
    df = run(
        http=http,
        dom2split=dom2split,
        domains=domains,
        sources=sources,
        k=a.urls_per_domain,
        seed=a.seed,
        cache_dir=cache,
        workers=a.workers,
        max_per_template=a.max_per_template,
        max_url_len=a.max_url_len,
        hf_prefill_rows=a.hf_prefill_rows,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    report(df, len(domains))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()