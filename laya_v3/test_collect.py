import gzip
import json
import random
from pathlib import Path

import pandas as pd
import tldextract

import collect_benign_paths as cb
import urlprep as up

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


class FakeHttp:
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, kind="site", max_bytes=0, **kwargs):
        self.calls.append((url, dict(params or {})))
        if url == cb.CC_COLLINFO:
            return json.dumps([{"id": "CC-MAIN-X", "cdx-api": "https://index.commoncrawl.org/CC-MAIN-X-index"}]).encode()
        if url.endswith("-index"):
            if params and params.get("showNumPages"):
                return json.dumps({"pages": 7, "pageSize": 5, "blocks": 30}).encode()
            urls = ["https://www.example.com/blog/post-1", "https://docs.example.com/guide/start?lang=en",
                    "https://example.com/img/logo.png", "https://example.com/u?email=a%40b.com",
                    "https://other.org/x/y", "https://example.com/", "https://example.com/login?next=/home"]
            return "\n".join(json.dumps({"url": u}) for u in urls).encode()
        if url == "https://example.com/robots.txt":
            return b"User-agent: *\nDisallow: /x\nSitemap: https://example.com/sitemap_index.xml\n"
        if url == "https://example.com/sitemap_index.xml":
            return b"<sitemapindex><sitemap><loc>https://example.com/s1.xml.gz</loc></sitemap></sitemapindex>"
        if url == "https://example.com/s1.xml.gz":
            body = "<urlset>" + "".join(f"<url><loc>https://example.com/news/{i}/story-{i}</loc></url>" for i in range(50)) + \
                   "<url><loc><![CDATA[https://example.com/a&amp;b/page.php?id=5]]></loc></url></urlset>"
            return gzip.compress(body.encode())
        return None


def test_parse_helpers():
    assert cb.parse_robots_sitemaps("Sitemap: https://a/x.xml\nsitemap: https://a/y.xml") == ["https://a/x.xml", "https://a/y.xml"]
    assert cb.parse_locs("<loc> https://a/1 </loc><LOC><![CDATA[https://a/2?x=1&amp;y=2]]></LOC>") == ["https://a/1", "https://a/2?x=1&y=2"]


def test_acceptable_filters():
    ok = lambda u: cb.acceptable(u, "example.com") is not None
    assert ok("https://docs.example.com/guide/start?lang=en")
    assert not ok("https://example.com/")                     # bare root
    assert not ok("https://other.org/x")                      # other registrable domain
    assert not ok("https://example.com/logo.png")             # binary
    assert not ok("https://example.com/u?email=a%40b.com")    # PII
    assert not ok("https://example.com/a?password=hunter2")   # secret
    assert not ok("https://user@example.com/a")               # userinfo
    assert not ok("http://1.2.3.4/a")                         # IP
    assert ok("https://example.com/page.php?id=5")            # .php kept


def test_select_diversifies_templates():
    cands = [f"https://example.com/product/{i}" for i in range(100)] + ["https://example.com/about", "https://example.com/blog/x/y"]
    sel = cb.select_urls("example.com", cands, 6, random.Random(0))
    assert len(sel) == 4  # 2 product templates-instances + about + blog (max 2 per template)
    assert sum("/product/" in u for _, u, _ in sel) == 2


def test_run_end_to_end_and_resume(tmp_path):
    http = FakeHttp()
    d2s = {"example.com": "train"}
    df = cb.run(http, d2s, ["example.com"], ["cdx", "sitemap"], 6, 1, tmp_path, workers=1)
    assert set(df.split) == {"train"} and (df.domain == "example.com").all() and len(df) >= 4
    assert not df.url.str.contains("logo.png|email=|other.org").any()
    assert set(df.source) <= {"cdx", "sitemap"}
    n_calls = len(http.calls)
    http2 = FakeHttp()
    df2 = cb.run(http2, d2s, ["example.com"], ["cdx", "sitemap"], 6, 1, tmp_path, workers=1)
    assert len(df2) == len(df)
    assert all(c[0] == cb.CC_COLLINFO for c in http2.calls)  # only collinfo, domain served from cache


def test_load_seeds_detects_leak(tmp_path):
    a = pd.DataFrame({"label": [0, 1], "domain": ["a.com", "x.top"]})
    b = pd.DataFrame({"label": [0], "domain": ["a.com"]})
    a.to_parquet(tmp_path / "a.parquet"); b.to_parquet(tmp_path / "b.parquet")
    import pytest
    with pytest.raises(ValueError):
        cb.load_seeds([f"train={tmp_path/'a.parquet'}", f"val={tmp_path/'b.parquet'}"])


def test_pick_domains_per_split():
    d2s = {f"t{i}.com": "train" for i in range(100)} | {f"v{i}.com": "val" for i in range(10)}
    ds = cb.pick_domains(d2s, {"train": 20, "val": 5}, 0, 1)
    assert sum(d.startswith("t") for d in ds) == 20 and sum(d.startswith("v") for d in ds) == 5
