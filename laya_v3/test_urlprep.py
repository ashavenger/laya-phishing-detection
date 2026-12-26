import random
import re

import pytest

import urlprep as up
from urlprep import canonical_str as cs

up.set_extractor(__import__("tldextract").TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


class FakeTok:
    """Fast-tokenizer stand-in: runs of letters/digits chunked to <=4 chars, 1 token per other char."""
    cls_token_id, sep_token_id, mask_token_id, mask_token = 1, 2, 3, "[MASK]"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False, max_length=None):
        toks = []
        for m in re.finditer(r"[A-Za-z]+|\d+|.", text, flags=re.S):
            s, e = m.span()
            if m.group().isalnum():
                for i in range(s, e, 4):
                    toks.append((i, min(e, i + 4)))
            else:
                toks.append((s, e))
        if truncation and max_length:
            toks = toks[:max_length]
        out = {"input_ids": [hash(text[a:b]) & 0xFFFF for a, b in toks]}
        if return_offsets_mapping:
            out["offset_mapping"] = toks
        return out


TOK = FakeTok()


# ---------------- canonicalization ----------------
@pytest.mark.parametrize("raw,expected", [
    ("https://Example.COM", "https://example.com/"),
    ("example.com/a/b", "https://example.com/a/b"),
    ("//example.com/x", "https://example.com/x"),
    ("HTTP://example.com:80/x", "http://example.com/x"),
    ("https://example.com:443/x", "https://example.com/x"),
    ("https://example.com:80/x", "https://example.com:80/x"),
    ("wss://example.com/s", "https://example.com/s"),
    ("ws://example.com:80/s", "http://example.com/s"),
    ("https://example.com./x", "https://example.com/x"),
    ("https://example.com/a/./b/../c", "https://example.com/a/c"),
    ("https://example.com/x#frag", "https://example.com/x"),
    ("https://example.com?x=1", "https://example.com/?x=1"),
    ("https://example.com\\a\\b", "https://example.com/a/b"),
    ("  https://exa\nmple.com/x\t ", "https://example.com/x"),
    ("example.com:8080/x", "https://example.com:8080/x"),
    ("https://google.com@evil.tld/login", "https://google.com@evil.tld/login"),
    ("https://evil.tld\\@google.com/", "https://evil.tld/@google.com/"),
    ("http://3232235777/x", "http://192.168.1.1/x"),
    ("http://0xC0.0xA8.1/x", "http://192.168.0.1/x"),
    ("http://[::1]:8080/", "http://[::1]:8080/"),
    ("https://l.wl.co/l?u=https%3A%2F%2Fqr-codes.io%2FVciZdS", "https://l.wl.co/l?u=https://qr-codes.io/VciZdS"),
    ("https://example.com/a%2fb%20c", "https://example.com/a/b%20c"),
])
def test_canonical(raw, expected):
    assert cs(raw) == expected


def test_idn_to_punycode_and_flag():
    c = up.canonicalize("https://bücher.example/")
    assert c.host == "xn--bcher-kva.example" and c.is_idn
    assert up.canonicalize("https://xn--bcher-kva.example/").is_idn


def test_non_web_scheme_passthrough():
    c = up.canonicalize("javascript:alert(1)")
    assert not c.is_web and c.render() == "javascript:alert(1)"


def test_signals_are_kept():
    c = up.canonicalize("http://user:pw@1.2.3.4:8080/p?q=1")
    assert c.has_userinfo and c.is_ip and c.port == 8080 and c.scheme == "http"


def test_idempotent():
    for u in ["https://A.b.com:443/x/../y?z=%41#f", "bit.ly/4g7zNdf", "http://[::1]/", "ws://x.com\\y"]:
        once = cs(u)
        assert cs(once) == once


# ---------------- truncation ----------------
def long_host():
    return "https://" + ".".join(["login", "paypal", "com"] + [f"verify{i}" for i in range(40)]) + ".evil-domain.top/a"


def test_fit_short_url_untouched():
    r = up.fit_url_to_budget("https://example.com/", TOK, 400)
    assert not r.truncated and r.text == "https://example.com/"


def test_fit_never_cuts_registrable_domain():
    r = up.fit_url_to_budget(long_host(), TOK, 60)
    assert r.truncated and r.host_truncated
    assert "evil-domain.top" in r.text and up.MARK in r.text
    assert r.n_tokens <= 60


def test_fit_path_head_tail_marker_and_budget():
    u = "https://example.com/" + "/".join(f"seg{i}" for i in range(200)) + "/final.php?token=abc123"
    r = up.fit_url_to_budget(u, TOK, 80)
    assert r.truncated and r.n_tokens <= 80
    assert r.text.startswith("https://example.com/seg0")
    assert r.text.endswith("abc123") and up.MARK in r.text


@pytest.mark.parametrize("room", [16, 24, 48, 120, 400])
def test_fit_always_within_budget(room):
    rng = random.Random(room)
    for _ in range(40):
        u = "https://" + ".".join("".join(rng.choices("abcdefgh", k=rng.randint(2, 12))) for _ in range(rng.randint(2, 30))) \
            + "/" + "/".join("".join(rng.choices("xyz123", k=rng.randint(1, 20))) for _ in range(rng.randint(0, 40))) \
            + ("?" + "&".join(f"k{i}=v{i}" * 3 for i in range(rng.randint(0, 30))) if rng.random() < .5 else "")
        r = up.fit_url_to_budget(u, TOK, room)
        assert r.n_tokens <= room, (room, r)


def test_userinfo_padding_is_capped():
    u = "https://" + "paypal.com-" * 40 + "@evil.tld/x"
    r = up.fit_url_to_budget(u, TOK, 60)
    assert "@evil.tld" in r.text and r.n_tokens <= 60


def test_compute_room_matches_builder_layout():
    room = up.compute_room(TOK, 512, 192)
    assert 0 < room < 512


# ---------------- ops are label-agnostic and well-formed ----------------
def test_ops_apply_only_when_feature_missing():
    rng = random.Random(0)
    root = up.canonicalize("https://example.com/")
    assert up.op_add_template_path(root, rng).has_path
    assert up.op_add_template_path(up.canonicalize("https://example.com/a"), rng) is None
    assert up.op_add_query(root, rng).has_query
    assert up.op_add_subdomain(root, rng).host.endswith(".example.com")
    assert up.op_add_subdomain(up.canonicalize("https://a.example.com/"), rng) is None
    assert up.op_add_port(root, rng).port in up.EXTRA_PORTS
    assert up.op_flip_scheme(root, rng).scheme == "http"


def test_template_paths_include_user_seed_vocab_and_phishy_words():
    rng = random.Random(1)
    seen = " ".join(up.sample_template_path(rng) for _ in range(4000))
    for w in ["login", "auth", "docs", "api/v", "about", "products", "checkout", "verify", "secure"]:
        assert w in seen


def test_url_features():
    f = up.url_features("http://login.pc-oubogame.com/?C7kb1NMEbAG00JaRwHtOjXHk=")
    assert f["has_subdomain"] == 1 and f["has_query"] == 1 and f["is_http"] == 1 and f["has_path"] == 0
    f2 = up.url_features("https://syzszz.com/")
    assert f2["has_path"] == 0 and f2["has_subdomain"] == 0


# ---------------- perturbation suite ----------------
SAMPLE = ["https://syzszz.com/", "https://killercoda.com/docs/start", "https://ntwananotech.co.za/fayiii/surport.php",
          "https://taxasnovas.online/?0sOveAeSuq8RS6M=", "https://login.pc-oubogame.com/?C7kb1NMEbAG00JaRwHtOjXHk=",
          "http://allegrolokalnie.ofertaa7564254535876.sbs/oferta/robot-koszacy"]


def test_canonical_invariance_on_sample():
    assert up.canonical_invariance_failures(SAMPLE) == []


def test_visible_variants_differ_from_base():
    v = up.perturb_variants("https://killercoda.com/docs/start")
    assert cs(v["scheme_flip"]) != cs("https://killercoda.com/docs/start")
    assert ":8080" in cs(v["port_8080"])


def test_flip_rate_with_dummy_model():
    def dummy(urls):  # depends only on registrable domain => invariant to everything
        return [0.9 if "evil" in up.canonicalize(u).host else 0.1 for u in urls]
    r = up.flip_rate(dummy, SAMPLE + ["https://evil.top/login"])
    assert all(v["flip_rate"] == 0 for v in r.values())

    def path_biased(urls):  # the V2 shortcut: P(phish) = has_path
        return [0.9 if up.canonicalize(u).has_path else 0.1 for u in urls]
    r2 = up.flip_rate(path_biased, SAMPLE)
    assert r2["root_no_slash"]["flip_rate"] == 0  # canonicalization neutralizes it


def test_platform_host_keeps_attacker_label():
    # web.app / github.io / blogspot.com are PSL *private* suffixes: the attacker's label sits left of them
    for plat in ["web.app", "github.io", "blogspot.com"]:
        u = "https://" + ".".join(f"l{i}" for i in range(40)) + f".attackerlabel.{plat}/x"
        r = up.fit_url_to_budget(u, TOK, 60)
        assert r.host_truncated and f"attackerlabel.{plat}" in r.text and r.n_tokens <= 60


def test_normal_documentation_hosts_are_never_truncated():
    for u in ["https://docs.python.org/3/library/re.html", "https://accounts.google.com/ServiceLogin",
              "https://learn.microsoft.com/en-us/azure/", "https://kubernetes.io/docs/concepts/"]:
        r = up.fit_url_to_budget(u, TOK, 400)
        assert not r.host_truncated and not r.truncated


def test_platform_host_feature_is_dynamic_not_a_list():
    f = up.url_features
    assert f("https://anything-123.vercel.app/login")["is_platform_host"] == 1
    assert f("https://x.y.web.app/")["is_platform_host"] == 1
    assert f("https://someuser.github.io/p")["is_platform_host"] == 1
    assert f("https://docs.python.org/3/")["is_platform_host"] == 0
    assert f("https://evil-domain.top/login")["is_platform_host"] == 0
    assert f("http://1.2.3.4/x")["is_platform_host"] == 0
