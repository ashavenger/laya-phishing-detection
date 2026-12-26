import random
import numpy as np
import pandas as pd
import tldextract
import urlprep as up
import augment_dataset as ad
import audit_shortcuts as au

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


def make_train(n_b=3000, n_p=1000, seed=0):
    r = random.Random(seed)
    rows = []
    for i in range(n_b):
        d = f"{''.join(r.choices('abcdefghij', k=7))}{i}.com"
        rows.append((f"https://{d}/", 0, "tranco", d))
    for i in range(n_p):
        d = f"{''.join(r.choices('klmnopqrst', k=8))}{i}.{r.choice(['top','xyz','sbs'])}"
        sub = "login." if r.random() < 0.3 else ""
        sch = "http" if r.random() < 0.15 else "https"
        path = "" if r.random() < 0.28 else "/" + r.choice(["oferta", "o", "fayiii"]) + f"/{r.randint(1,10**6)}.php"
        q = f"?{''.join(r.choices('abcXYZ019', k=18))}=" if r.random() < 0.4 else ""
        rows.append((f"{sch}://{sub}{d}{path}{q}", 1, "phishtank", d))
    return pd.DataFrame(rows, columns=["url", "label", "source", "domain"])


def crawled_for(train, per=3, seed=1):
    r = random.Random(seed)
    rows = []
    for d in train.loc[train.label == 0, "domain"].sample(800, random_state=seed):
        for _ in range(per):
            rows.append((f"https://www.{d}/{r.choice(['blog','shop','news'])}/{r.randint(1,9999)}", 0, "cc_cdx", d, "train"))
    return pd.DataFrame(rows, columns=["url", "label", "source", "domain", "split"])


def test_marginals_match_and_leak_is_gone():
    tr = make_train()
    before = au.run(tr, None, None, do_probes=False)["single_feature_auc"]
    assert before["has_path"] > 0.8
    out = ad.build(tr, crawled_for(tr), seed=3, verbose=False)
    after = au.run(out, None, None, do_probes=False)["single_feature_auc"]
    for f in ["has_path", "has_query", "has_subdomain", "is_http"]:
        assert abs(after[f] - 0.5) < 0.06, (f, after[f])


def test_synthetic_op_content_is_label_independent():
    tr = make_train(seed=5)
    out = ad.build(tr, None, seed=4, verbose=False)
    syn = out[out.is_synthetic & out.aug_ops.str.contains("path")]
    # same template vocabulary must show up in both classes (content never depends on label)
    vocab = ["login", "verify", "docs", "checkout", "secure"]
    for w in vocab:
        r = syn.groupby("label")["url"].apply(lambda s: s.str.contains(f"/{w}").mean())
        if len(r) == 2:
            assert abs(r[0] - r[1]) < 0.05, (w, r.to_dict())


def test_no_synthetic_for_eval_split():
    tr = make_train(seed=6)
    out = ad.build(tr, crawled_for(tr), seed=1, synthetic=False, verbose=False)
    assert not out.is_synthetic.any()
    assert (out.url.str.contains("/blog|/shop|/news")).sum() > 0


def test_domain_membership_preserved():
    tr = make_train(seed=7)
    cr = crawled_for(tr)
    cr.loc[0, "domain"] = "not-in-this-split.com"
    out = ad.build(tr, cr, seed=2, verbose=False)
    assert "not-in-this-split.com" not in set(out.domain)


def test_additive_expansion():
    tr = make_train(n_b=500, n_p=200, seed=8)
    out = ad.build(tr, None, seed=8, verbose=False, additive=True)
    assert len(out) > len(tr) * 1.5, f"Expected expansion, got {len(out)} vs {len(tr)}"
    after = au.run(out, None, None, do_probes=False)["single_feature_auc"]
    assert abs(after["has_path"] - 0.5) < 0.10, f"has_path AUC too high: {after['has_path']}"

