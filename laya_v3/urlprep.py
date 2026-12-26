"""urlprep.py - URL canonicalization, structure-aware token-budget fitting and
label-agnostic perturbations for the Laya phishing-URL classifier.

Design rules
------------
1. canonicalize() is deterministic and is applied identically at train time and
   inference time. It removes *surface* variation (scheme case, default ports,
   fragments, trailing dots, dot-segments, schemeless input, ws/wss, backslashes,
   IPv4 obfuscation) but KEEPS real signals (non-default port, userinfo '@',
   IP host, punycode, http vs https) as explicit parts of the string.
2. fit_url_to_budget() never cuts the registrable domain of the host, and cuts
   path+query head+tail with an explicit marker instead of silently chopping the
   tail.
3. Augmentation ops never see the label. Class-specific *rates* are chosen at the
   dataset level (augment_dataset.py); the op *content* is identical for both
   classes, so an op can never leak the label.
"""
from __future__ import annotations

import ipaddress
import random
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

MARK = "[...]"
WEB_SCHEMES = {"http", "https", "ftp", "ftps", "ws", "wss"}
SCHEME_ALIAS = {"ws": "http", "wss": "https"}
DEFAULT_PORTS = {"http": 80, "https": 443, "ftp": 21}

_C0_SPACE = "".join(chr(c) for c in range(0x21))
_TAB_NL = re.compile(r"[\t\r\n]")
_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")
_PORT_AFTER_COLON = re.compile(r"^\d+(?:[/?#\\]|$)")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")

# --------------------------------------------------------------------------
# public-suffix handling (ICANN section only, matches the existing `domain` column:
# karushihmemer.web.app -> web.app)
# --------------------------------------------------------------------------
_EXTRACTOR = None
_EXTRACTOR_PRIV = None  # same list + PSL *private* section (web.app, github.io, blogspot.com ...)
_EXT_KW: dict = {}


def get_extractor(cache_dir: Optional[str] = None, offline: bool = False):
    """Lazy tldextract instance (ICANN section only, matches the `domain` column).
    offline=True uses the snapshot bundled with the package (no network).
    cache_dir points at e.g. data/.tld_cache."""
    global _EXTRACTOR, _EXTRACTOR_PRIV, _EXT_KW
    if _EXTRACTOR is None:
        import tldextract

        _EXT_KW = {"cache_dir": cache_dir}
        if offline:
            _EXT_KW["suffix_list_urls"] = ()
        _EXTRACTOR = tldextract.TLDExtract(**_EXT_KW)
        _EXTRACTOR_PRIV = None
    return _EXTRACTOR


def set_extractor(extractor, **kw) -> None:
    """Inject an extractor (tests). kw are the TLDExtract kwargs used to build the private-aware twin."""
    global _EXTRACTOR, _EXTRACTOR_PRIV, _EXT_KW
    _EXTRACTOR, _EXTRACTOR_PRIV, _EXT_KW = extractor, None, kw


def private_registered_domain(host: str) -> str:
    """Registered domain INCLUDING platform suffixes: karushihmemer.web.app -> karushihmemer.web.app
    (the ICANN-only view gives web.app, which would hide the attacker-controlled label)."""
    global _EXTRACTOR_PRIV
    if not host or host.startswith("["):
        return ""
    if _EXTRACTOR_PRIV is None:
        import tldextract

        get_extractor()
        _EXTRACTOR_PRIV = tldextract.TLDExtract(include_psl_private_domains=True, **_EXT_KW)
    r = _EXTRACTOR_PRIV(host)
    reg = getattr(r, "top_domain_under_public_suffix", None)
    return r.registered_domain if reg is None else reg  # tldextract < 5.3 fallback


def host_parts(host: str) -> Tuple[str, str]:
    """Return (subdomain, registered_domain). IPs/empty -> ('', host)."""
    if not host or host.startswith("["):
        return "", host
    r = get_extractor()(host)
    reg = getattr(r, "top_domain_under_public_suffix", None)
    if reg is None:  # tldextract < 5.3
        reg = r.registered_domain
    if not reg:
        return "", host
    return r.subdomain, reg


# --------------------------------------------------------------------------
# canonicalization
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CanonURL:
    scheme: str
    userinfo: str
    host: str
    port: Optional[int]
    path: str
    query: str
    fragment: str = ""
    had_scheme: bool = True
    is_web: bool = True
    is_ip: bool = False
    is_idn: bool = False

    @property
    def has_path(self) -> bool:
        return self.path not in ("", "/")

    @property
    def has_query(self) -> bool:
        return bool(self.query)

    @property
    def has_userinfo(self) -> bool:
        return bool(self.userinfo)

    def render(self) -> str:
        if not self.is_web:
            return f"{self.scheme}:{self.path}"
        auth = (self.userinfo + "@" if self.userinfo else "") + self.host
        if self.port is not None:
            auth += f":{self.port}"
        out = f"{self.scheme}://{auth}{self.path}"
        if self.query:
            out += "?" + self.query
        if self.fragment:
            out += "#" + self.fragment
        return out


def _pct_norm(s: str, decode: bool) -> str:
    """Upper-case %xx; optionally decode printable ASCII (except '%') so an
    embedded redirect target such as u=https%3A%2F%2Fevil.tld is visible."""

    def sub(m: "re.Match[str]") -> str:
        c = int(m.group(1), 16)
        if decode and 0x21 <= c <= 0x7E and c != 0x25:
            return chr(c)
        return "%" + m.group(1).upper()

    return _PCT.sub(sub, s)


def _remove_dot_segments(path: str) -> str:
    if not path:
        return path
    segs = path.split("/")
    out: List[str] = []
    for i, seg in enumerate(segs):
        last = i == len(segs) - 1
        if seg == ".":
            if last:
                out.append("")
            continue
        if seg == "..":
            if len(out) > 1:
                out.pop()
            if last:
                out.append("")
            continue
        out.append(seg)
    res = "/".join(out)
    return res if res.startswith("/") else "/" + res


def _ipv4_number(s: str) -> Optional[int]:
    if s == "":
        return None
    base = 10
    if s[:2].lower() == "0x":
        s, base = s[2:], 16
    elif len(s) > 1 and s[0] == "0":
        s, base = s[1:], 8
    if s == "":
        return 0
    try:
        return int(s, base)
    except ValueError:
        return None


def normalize_ipv4(host: str) -> Optional[str]:
    """WHATWG-style IPv4 parsing: handles 3232235777, 0xC0A80001, 0300.0250.0.1, 192.168.1."""
    parts = host.split(".")
    if not 1 <= len(parts) <= 4:
        return None
    nums: List[int] = []
    for p in parts:
        n = _ipv4_number(p)
        if n is None:
            return None
        nums.append(n)
    if any(n > 255 for n in nums[:-1]) or nums[-1] >= 256 ** (5 - len(nums)):
        return None
    ip = nums[-1]
    for i, n in enumerate(nums[:-1]):
        ip += n * 256 ** (3 - i)
    return ".".join(str((ip >> s) & 255) for s in (24, 16, 8, 0))


def canonicalize(url: str, *, decode_pct: bool = True, keep_fragment: bool = False) -> CanonURL:
    raw = _TAB_NL.sub("", url.strip(_C0_SPACE))
    m = _SCHEME_RE.match(raw)
    had_scheme = False
    if m and not _PORT_AFTER_COLON.match(raw[m.end():]):
        scheme = m.group(1).lower()
        rest = raw[m.end():]
        had_scheme = True
        if scheme not in WEB_SCHEMES:  # javascript:, data:, mailto: ...
            return CanonURL(scheme, "", "", None, rest, "", had_scheme=True, is_web=False)
    else:
        scheme = "https"
        rest = raw

    # backslash == slash for special schemes (only before ? or #)
    cut = min([i for i in (rest.find("?"), rest.find("#")) if i >= 0] or [len(rest)])
    rest = rest[:cut].replace("\\", "/") + rest[cut:]
    rest = rest.lstrip("/")

    rest, _, frag = rest.partition("#")
    rest, _, query = rest.partition("?")
    i = rest.find("/")
    authority, path = (rest, "") if i < 0 else (rest[:i], rest[i:])

    userinfo, _at, hostport = authority.rpartition("@")
    port: Optional[int] = None
    if hostport.startswith("["):
        end = hostport.find("]")
        host = hostport if end < 0 else hostport[: end + 1]
        tail = "" if end < 0 else hostport[end + 1:]
        if tail.startswith(":") and tail[1:].isdigit():
            port = int(tail[1:])
    else:
        h, colon, p = hostport.rpartition(":")
        if colon and p.isdigit():
            host, port = h, int(p)
        elif colon and p == "":
            host = h
        else:
            host = hostport
    if port is not None and port > 65535:
        port = None

    scheme = SCHEME_ALIAS.get(scheme, scheme)
    is_ip = is_idn = False
    host = _pct_norm(host, True).strip(".").lower()
    if host.startswith("["):
        is_ip = True
        try:
            host = "[" + ipaddress.IPv6Address(host[1:-1]).compressed + "]"
        except ValueError:
            pass
    else:
        if any(ord(ch) > 127 for ch in host):
            try:
                host = host.encode("idna").decode("ascii")
            except UnicodeError:
                pass
        v4 = normalize_ipv4(host)
        if v4 is not None:
            host, is_ip = v4, True
        elif any(lbl.startswith("xn--") for lbl in host.split(".")):
            is_idn = True

    if port is not None and port == DEFAULT_PORTS.get(scheme):
        port = None

    path = _pct_norm(_remove_dot_segments(path) or "/", decode_pct)
    query = _pct_norm(query, decode_pct)
    return CanonURL(
        scheme, userinfo, host, port, path, query,
        fragment=_pct_norm(frag, decode_pct) if keep_fragment else "",
        had_scheme=had_scheme, is_web=True, is_ip=is_ip, is_idn=is_idn,
    )


def canonical_str(url: str, **kw) -> str:
    return canonicalize(url, **kw).render()


# --------------------------------------------------------------------------
# structure-aware truncation to a token budget
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FitResult:
    text: str
    truncated: bool
    host_truncated: bool
    n_tokens: int


def _ntok(tok, s: str) -> int:
    return len(tok(s, add_special_tokens=False)["input_ids"])


def _head_tail(s: str, tok, n: int, head_frac: float = 0.7) -> str:
    """Keep ~n tokens of s: head_frac from the front, rest from the back, MARK between."""
    if n <= 0:
        return ""
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    if len(offs) <= n:
        return s
    m = _ntok(tok, MARK)
    keep = max(1, n - m)
    head_n = max(1, int(round(keep * head_frac)))
    tail_n = keep - head_n
    head = s[: offs[head_n - 1][1]]
    tail = s[offs[-tail_n][0]:] if tail_n > 0 else ""
    return head + MARK + tail


def _fit_host(host: str, tok, budget: int) -> Tuple[str, bool]:
    if _ntok(tok, host) <= budget or host.startswith("["):
        return host, False
    reg = private_registered_domain(host)  # platform-aware: never cut the attacker's own label
    k = len(reg.split(".")) if reg and host.endswith(reg) else 2
    labels = host.split(".")
    tail = ".".join(labels[-k:])
    heads = labels[:-k]
    avail = budget - _ntok(tok, "." + tail) - _ntok(tok, "." + MARK)
    kept: List[str] = []
    for lbl in heads:
        cand = ".".join(kept + [lbl])
        if _ntok(tok, cand) > avail:
            break
        kept.append(lbl)
    if len(kept) == len(heads):
        return host, False
    return ".".join(kept + [MARK, tail]), True


def fit_url_to_budget(
    url: str,
    tok,
    room: int,
    *,
    host_budget: int = 48,
    userinfo_cap_chars: int = 48,
    head_frac: float = 0.7,
    canon_kwargs: Optional[dict] = None,
) -> FitResult:
    """Return the canonical URL text that tokenizes to <= room tokens.

    tok must be a *fast* HF tokenizer (needs return_offsets_mapping) or any callable
    with the same contract. The registrable domain (eTLD+1) of the host is never cut.
    """
    c = canonicalize(url, **(canon_kwargs or {}))
    full = c.render()
    if _ntok(tok, full) <= room:
        return FitResult(full, False, False, _ntok(tok, full))
    if not c.is_web or room < 16:
        out = _hard_trim(full, tok, room)
        return FitResult(out, True, False, _ntok(tok, out))

    ui = c.userinfo
    if len(ui) > userinfo_cap_chars:
        half = userinfo_cap_chars // 2
        ui = ui[:half] + MARK + ui[-half:]
    host, host_cut = _fit_host(c.host, tok, min(host_budget, room // 2))
    auth = (ui + "@" if ui else "") + host + (f":{c.port}" if c.port is not None else "")
    prefix = f"{c.scheme}://{auth}"
    pq = c.path + (("?" + c.query) if c.query else "")

    budget = room - _ntok(tok, prefix)
    for _ in range(6):  # tokenization is not additive at joins: shrink until it fits
        body = _head_tail(pq, tok, budget, head_frac)
        text = prefix + body
        n = _ntok(tok, text)
        if n <= room:
            return FitResult(text, True, host_cut, n)
        budget -= max(1, n - room)
    out = _hard_trim(text, tok, room)
    return FitResult(out, True, host_cut, _ntok(tok, out))


def _hard_trim(s: str, tok, room: int) -> str:
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _ntok(tok, s[:mid]) <= room:
            lo = mid
        else:
            hi = mid - 1
    return s[:lo]


def compute_room(tok, max_len: int = 512, head_max_len: int = 192) -> int:
    """URL token room left by lightning_full_train_v2.build_prompt_sequence
    (mirrors its header/option budgeting)."""
    opts = ["legitimate", "phishing"]
    head_ids = tok("choice question: Is this URL legitimate or phishing?", add_special_tokens=False)["input_ids"]
    opt_ids = [[0] + tok(" " + o, add_special_tokens=False, truncation=True, max_length=48)["input_ids"] for o in opts]
    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    head_ids = head_ids[: max(8, opt_budget)]
    prefix_len = 1 + len(head_ids) + 1 + sum(len(o) for o in opt_ids) + 1
    return max(0, max_len - prefix_len - 1)


# --------------------------------------------------------------------------
# label-agnostic augmentation ops (operate on CanonURL)
# --------------------------------------------------------------------------
SECTIONS = ["login", "signin", "auth", "account", "docs", "api", "about", "products", "checkout",
            "help", "support", "blog", "pricing", "contact", "faq", "terms", "privacy", "careers",
            "news", "download", "status", "developers", "search", "store", "cart", "profile",
            "settings", "dashboard", "verify", "secure", "update", "billing", "pay"]
LEAVES = ["index", "overview", "getting-started", "new", "list", "details", "guide", "reference",
          "summary", "latest", "start", "home", "view", "edit", "confirm", "recover", "reset", "session"]
EXTS = ["", "", "", ".html", ".php", ".aspx", ".jsp", ".htm"]
SUBDOMAINS = ["www", "accounts", "login", "auth", "docs", "api", "mail", "support", "help", "blog",
              "shop", "app", "m", "dev", "portal", "secure", "my", "status", "store"]
EXTRA_PORTS = [81, 3000, 4443, 8000, 8080, 8081, 8443, 8888]
_UTM = {"utm_source": ["newsletter", "google", "twitter", "facebook"],
        "utm_medium": ["email", "cpc", "social"],
        "utm_campaign": ["spring_sale", "launch", "q4"],
        "ref": ["home", "nav", "footer"], "lang": ["en", "en-US", "de"],
        "next": ["/dashboard", "/home"], "q": ["login", "help", "pricing"]}


def sample_template_path(rng: random.Random) -> str:
    if rng.random() < 0.12:
        p = f"/api/v{rng.choice([1, 2, 3])}/{rng.choice(SECTIONS)}"
    else:
        depth = rng.choices([1, 2, 3], [0.5, 0.35, 0.15])[0]
        segs = [rng.choice(SECTIONS)] + [rng.choice(LEAVES + SECTIONS) for _ in range(depth - 1)]
        if rng.random() < 0.2:
            segs.append(str(rng.randint(1, 10 ** rng.randint(2, 7))))
        p = "/" + "/".join(segs)
    ext = rng.choice(EXTS)
    if ext and not p.rsplit("/", 1)[-1].isdigit():
        p += ext
    if rng.random() < 0.12 and not ext:
        p += "/"
    return p


def sample_query(rng: random.Random) -> str:
    keys = rng.sample(sorted(_UTM) + ["page", "id"], rng.choice([1, 1, 2, 3]))
    parts = []
    for k in keys:
        if k == "page":
            parts.append(f"page={rng.randint(1, 20)}")
        elif k == "id":
            parts.append(f"id={rng.randint(1, 10 ** rng.randint(2, 8))}")
        else:
            parts.append(f"{k}={rng.choice(_UTM[k])}")
    return "&".join(parts)


def op_flip_scheme(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.scheme not in ("http", "https"):
        return None
    new = "http" if c.scheme == "https" else "https"
    return replace(c, scheme=new)


def op_add_port(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.port is not None or c.is_ip:
        return None
    return replace(c, port=rng.choice(EXTRA_PORTS))


def op_add_subdomain(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.is_ip:
        return None
    sub, reg = host_parts(c.host)
    if sub or not reg:
        return None
    return replace(c, host=f"{rng.choice([x for x in SUBDOMAINS if x != 'www'])}.{c.host}")


def op_add_www(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.is_ip:
        return None
    sub, reg = host_parts(c.host)
    if sub or not reg:
        return None
    return replace(c, host="www." + c.host)


def op_add_template_path(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.has_path or not c.is_web:
        return None
    return replace(c, path=sample_template_path(rng))


def op_add_query(c: CanonURL, rng: random.Random) -> Optional[CanonURL]:
    if c.has_query or not c.is_web:
        return None
    return replace(c, query=sample_query(rng))


OPS: Dict[str, Callable[[CanonURL, random.Random], Optional[CanonURL]]] = {
    "path": op_add_template_path,
    "query": op_add_query,
    "subdomain": op_add_subdomain,
    "www": op_add_www,
    "http": op_flip_scheme,  # only applied to https rows by the dataset builder
    "port": op_add_port,
}


# --------------------------------------------------------------------------
# features (shared by audit + dataset builder)
# --------------------------------------------------------------------------
def url_features(url: str) -> Dict[str, float]:
    c = canonicalize(url)
    sub, reg = host_parts(c.host)
    priv = "" if c.is_ip else private_registered_domain(c.host)
    path_segs = [s for s in c.path.split("/") if s]
    last = path_segs[-1] if path_segs else ""
    return {
        "is_platform_host": float(bool(reg) and bool(priv) and priv != reg),
        "has_path": float(c.has_path),
        "has_query": float(c.has_query),
        "has_subdomain": float(bool(sub)),
        "has_www": float(c.host.startswith("www.")),
        "is_http": float(c.scheme == "http"),
        "has_port": float(c.port is not None),
        "has_userinfo": float(c.has_userinfo),
        "is_ip": float(c.is_ip),
        "is_idn": float(c.is_idn),
        "ext_php": float(last.lower().endswith((".php", ".asp", ".aspx", ".jsp"))),
        "path_depth": float(len(path_segs)),
        "url_len": float(len(c.render())),
        "host_len": float(len(c.host)),
        "query_len": float(len(c.query)),
        "n_host_labels": float(len(c.host.split("."))),
    }


# --------------------------------------------------------------------------
# perturbation suite (#6)
# --------------------------------------------------------------------------
# variants canonicalization must neutralize completely (canonical string identical to base)
INVARIANT_VARIANTS = ("schemeless", "upper_host", "trailing_dot", "default_port", "fragment",
                      "ws_scheme", "root_no_slash", "backslash_path")
# variants that remain visible to the model (should not flip the decision)
VISIBLE_VARIANTS = ("scheme_flip", "port_8080", "port_8443", "ftp_scheme")


def perturb_variants(url: str) -> Dict[str, str]:
    c = canonicalize(url)
    if not c.is_web or c.is_ip or c.port is not None:
        return {}
    base = c.render()
    scheme = c.scheme
    host, rest = c.host, base[len(f"{scheme}://") + len(c.host):] if not c.userinfo else None
    if rest is None:
        return {}
    v: Dict[str, str] = {}
    v["schemeless"] = f"{host}{rest}" if scheme == "https" else base
    v["upper_host"] = f"{scheme}://{host.upper()}{rest}"
    v["trailing_dot"] = f"{scheme}://{host}.{rest}"
    v["default_port"] = f"{scheme}://{host}:{DEFAULT_PORTS[scheme]}{rest}"
    v["fragment"] = base + "#top"
    v["ws_scheme"] = f"{'wss' if scheme == 'https' else 'ws'}://{host}{rest}"
    v["root_no_slash"] = base[:-1] if (c.path == "/" and not c.query) else base
    v["backslash_path"] = f"{scheme}://{host}{rest.replace('/', chr(92)) if rest.startswith('/') and not c.query else rest}"
    v["scheme_flip"] = f"{'http' if scheme == 'https' else 'https'}://{host}{rest}"
    v["port_8080"] = f"{scheme}://{host}:8080{rest}"
    v["port_8443"] = f"{scheme}://{host}:8443{rest}"
    v["ftp_scheme"] = f"ftp://{host}{rest}"
    return v


def canonical_invariance_failures(urls: Sequence[str]) -> List[Tuple[str, str, str, str]]:
    """Deterministic check: invariant variants must canonicalize to the base string."""
    bad = []
    for u in urls:
        base = canonical_str(u)
        for name, vu in perturb_variants(u).items():
            if name in INVARIANT_VARIANTS and canonical_str(vu) != base:
                bad.append((u, name, vu, canonical_str(vu)))
    return bad


def flip_rate(predict_p_phish: Callable[[List[str]], Sequence[float]], urls: Sequence[str],
              threshold: float = 0.5) -> Dict[str, Dict[str, float]]:
    """Model-level robustness. predict_p_phish must run the full pipeline
    (canonicalize -> fit -> model) on raw strings and return P(phishing)."""
    urls = list(urls)
    base = list(predict_p_phish(urls))
    names = INVARIANT_VARIANTS + VISIBLE_VARIANTS
    per: Dict[str, Tuple[List[str], List[int]]] = {n: ([], []) for n in names}
    for i, u in enumerate(urls):
        for n, vu in perturb_variants(u).items():
            per[n][0].append(vu)
            per[n][1].append(i)
    out: Dict[str, Dict[str, float]] = {}
    for n, (vus, idx) in per.items():
        if not vus:
            continue
        p = list(predict_p_phish(vus))
        flips = sum((p[j] >= threshold) != (base[i] >= threshold) for j, i in enumerate(idx))
        mad = sum(abs(p[j] - base[i]) for j, i in enumerate(idx)) / len(idx)
        out[n] = {"n": len(idx), "flip_rate": flips / len(idx), "mean_abs_dp": mad}
    return out
