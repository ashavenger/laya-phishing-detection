import random
import pandas as pd
import tldextract
import urlprep as up
import audit_shortcuts as au

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


def skewed(n_b=1500, n_p=500, seed=0):
    r = random.Random(seed)
    rows = []
    for i in range(n_b):
        rows.append((f"https://{''.join(r.choices('abcdefghij', k=7))}{i}.com/", 0))
    for i in range(n_p):
        host = f"{''.join(r.choices('klmnopqrst', k=8))}{i}.{r.choice(['top','xyz','sbs'])}"
        path = "" if r.random() < 0.28 else "/" + r.choice(["login", "verify", "oferta"]) + f"/{r.randint(1,10**6)}.php"
        rows.append((f"https://{host}{path}", 1))
    return pd.DataFrame(rows, columns=["url", "label"])


def test_audit_flags_has_path_shortcut():
    rep = au.run(skewed(), None, None, do_probes=False)
    auc = rep["single_feature_auc"]
    assert auc["has_path"] > 0.8
    assert rep["rates"].loc["has_path", "class0"] == 0.0
    leaks = rep["path_token_leak"]["phish_leaning"]["token"].tolist()
    assert "login" in leaks or "php" in leaks


def test_probes_run_domain_disjoint():
    tr, va = skewed(seed=1), skewed(seed=2)
    rep = au.run(tr, va, None, do_probes=True)
    assert rep["probes"]["path_query_only_auc"] > 0.8


def test_truncation_report_with_fake_tok():
    from test_urlprep import TOK
    df = pd.DataFrame({"url": ["https://a.com/", "https://b.com/" + "x/" * 600], "label": [0, 1]})
    t = au.truncation_report(df, TOK)
    assert t.set_index("label").loc[1, "needs_cut_after_canon_rate"] == 1.0
    assert t.set_index("label").loc[0, "needs_cut_after_canon_rate"] == 0.0
