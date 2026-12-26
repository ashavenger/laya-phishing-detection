import numpy as np
import pytest
import tldextract
from scipy.optimize import check_grad
from scipy.special import expit

import calibration as cal
import urlprep as up

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)
RNG = np.random.default_rng(0)


def make(n=30000, alpha=3.0, seed=0):
    r = np.random.default_rng(seed)
    z_true = r.normal(0, 2.5, n)
    y = (r.random(n) < expit(z_true)).astype(int)
    return alpha * z_true, y, z_true


def fake_feats(n, has_path):
    f = {k: np.zeros(n) for k in cal.SLICE_DIMS + cal.PHI_COLS}
    f["has_path"] = has_path.astype(float)
    f["log_len"] = np.log1p(np.where(has_path == 1, 80, 20)).astype(float)
    return f


def test_global_temperature_recovers_known_overconfidence():
    z, y, _ = make(alpha=3.0)
    T = cal.fit_temperature(z, y)
    assert 2.6 < T < 3.4
    before = cal.ece(expit(z), y, kind="pos")
    after = cal.ece(expit(z / T), y, kind="pos")
    assert after < before / 3


def test_metrics_sane():
    z, y, zt = make()
    m = cal.metrics(expit(zt), y)
    assert m["ece_top"] < 0.02 and 0.8 < m["auroc"] < 1
    assert m["fpr@95tpr"] < 0.8


def test_slice_temperature_beats_global_when_slices_differ():
    n = 40000
    r = np.random.default_rng(1)
    hp = (r.random(n) < 0.5).astype(int)
    z_true = r.normal(0, 2.0, n)
    y = (r.random(n) < expit(z_true)).astype(int)
    z = np.where(hp == 0, 3.0 * z_true, 0.6 * z_true)  # slice 0 over-confident, slice 1 under-confident
    feats = fake_feats(n, hp)
    g = cal.fit_calibrator("global", z, y, feats, {})
    s = cal.fit_calibrator("slice", z, y, feats, {})
    Ts = s.slice_model.temperatures(feats)
    assert 2.5 < Ts[hp == 0].mean() < 3.5 and 0.45 < Ts[hp == 1].mean() < 0.8
    for h in (0, 1):
        m = hp == h
        assert cal.ece(s.proba(z, feats)[m], y[m], kind="pos") < cal.ece(g.proba(z, feats)[m], y[m], kind="pos")
    groups = r.integers(0, 3000, n)
    best, summ = cal.select_by_grouped_cv(z, y, feats, groups, {})
    assert best in ("slice", "feature") and summ["global"]["nll"] > summ[best]["nll"]


def test_small_slices_fall_back_to_parent_and_are_serialisable(tmp_path):
    n = 4000
    r = np.random.default_rng(2)
    hp = (r.random(n) < 0.5).astype(int)
    z_true = r.normal(0, 2, n)
    y = (r.random(n) < expit(z_true)).astype(int)
    feats = fake_feats(n, hp)
    feats["platform"] = (r.random(n) < 0.01).astype(float)  # ~40 rows: too small for its own T
    h = cal.HierarchicalTemperature(min_n=300).fit(2 * z_true, y, feats)
    Ts = h.temperatures(feats)
    assert np.isfinite(Ts).all()
    d = cal.HierarchicalTemperature.from_dict(h.to_dict())
    assert np.allclose(d.temperatures(feats), Ts)


def test_feature_temperature_gradient_and_fit():
    n = 500
    r = np.random.default_rng(3)
    P = r.normal(size=(n, 8))
    z = r.normal(0, 3, n)
    y = (r.random(n) < 0.5).astype(int)
    ft = cal.FeatureTemperature(l2=1.0)
    f = lambda th: ft._obj(th, z, y, P)[0]
    g = lambda th: ft._obj(th, z, y, P)[1]
    th0 = r.normal(0, 0.3, 9)
    assert check_grad(f, g, th0) / (np.linalg.norm(g(th0)) + 1e-9) < 1e-4

    # heteroscedastic truth: T depends on length
    n = 30000
    L = r.integers(10, 200, n).astype(float)
    z_true = r.normal(0, 2.0, n)
    y = (r.random(n) < expit(z_true)).astype(int)
    T_true = 1.0 + 3.0 * (L > 100)
    z = T_true * z_true
    feats = {k: np.zeros(n) for k in cal.PHI_COLS}
    feats["log_len"] = np.log1p(L)
    m = cal.FeatureTemperature().fit(z, y, feats)
    Th = m.temperatures(z, feats)
    assert Th[L > 100].mean() > 2 * Th[L <= 100].mean()
    glob = cal.fit_temperature(z, y)
    assert cal.nll(expit(z / Th), y) < cal.nll(expit(z / glob), y)


def test_abstain_band_hits_targets_on_heldout():
    z, y, zt = make(60000, alpha=1.0, seed=5)
    p = expit(z)
    a, b = np.arange(len(p)) % 2 == 0, np.arange(len(p)) % 2 == 1
    band = cal.fit_abstain(p[a], y[a], max_fpr=0.05, max_fnr=0.10)
    dec = cal.abstain_decisions(p[b], band)
    rep = cal.decision_report(dec, y[b])
    assert band["targets_attainable"]
    assert rep["fpr_on_decided"] <= 0.05 + 0.01 and rep["fnr_on_decided"] <= 0.10 + 0.015
    assert 0 < rep["review_rate"] < 1


def test_conformal_class_conditional_coverage():
    z, y, zt = make(60000, alpha=1.0, seed=6)
    p = expit(z)
    a, b = np.arange(len(p)) % 2 == 0, np.arange(len(p)) % 2 == 1
    cf = cal.fit_conformal(p[a], y[a], alpha=0.1)
    pb, yb = p[b], y[b]
    in1 = (1 - pb) <= cf["q1"]
    in0 = pb <= cf["q0"]
    assert in1[yb == 1].mean() >= 0.9 - 0.01
    assert in0[yb == 0].mean() >= 0.9 - 0.01
    dec = cal.conformal_sets(pb, cf)
    assert set(np.unique(dec)) <= {-1, 0, 1}


URLS = ["https://syzszz.com/", "https://killercoda.com/docs/start", "https://ntwananotech.co.za/fayiii/surport.php",
        "https://taxasnovas.online/?0sOveAeSuq8RS6M=", "https://login.pc-oubogame.com/?C7kb1NMEbAG00JaRwHtOjXHk=",
        "https://abc123.vercel.app/login", "https://x.web.app/", "https://docs.python.org/3/library/re.html"] * 40


def test_features_and_json_roundtrip(tmp_path):
    tld = cal.build_tld_freq(URLS, min_count=5)
    feats = cal.cal_features(URLS, tld)
    assert feats["platform"][5] == 1 and feats["platform"][7] == 0
    assert feats["has_path"][0] == 0 and feats["has_path"][1] == 1
    r = np.random.default_rng(0)
    slots = np.stack([r.normal(0, 3, len(URLS)), r.normal(0, 3, len(URLS))], 1)
    y = (r.random(len(URLS)) < 0.5).astype(int)
    z = cal.margin_from_slots(slots)
    c = cal.fit_calibrator("slice", z, y, feats, tld, min_n=20, min_per_class=5)
    c.band = {"lo": 0.2, "hi": 0.8, "targets_attainable": True}
    c.conformal = {"q0": 0.7, "q1": 0.7, "alpha": 0.1}
    path = tmp_path / "cal.json"
    c.to_json(str(path))
    c2 = cal.Calibrator.from_json(str(path))
    a, b = c.predict(URLS, slots), c2.predict(URLS, slots)
    assert np.allclose(a["p_phish"], b["p_phish"]) and (a["decision_band"] == b["decision_band"]).all()


# ------------------------------------------------------------------ 2026 additions
def _feats(n):
    return {k: np.zeros(n) for k in cal.SLICE_DIMS + cal.PHI_COLS}


def test_platt_fixes_bias_that_temperature_scaling_cannot():
    r = np.random.default_rng(10)
    n = 40000
    zt = r.normal(0, 2.0, n)
    y = (r.random(n) < expit(zt)).astype(int)
    z = 2.0 * zt + 1.5                       # over-confident AND shifted (prior / data-builder shift)
    f = _feats(n)
    ts = cal.fit_calibrator("global", z, y, f, {})
    pl = cal.fit_calibrator("platt", z, y, f, {})
    p_true = expit(zt)
    assert np.abs(pl.proba(z, f) - p_true).mean() < 0.01
    assert np.abs(ts.proba(z, f) - p_true).mean() > 3 * np.abs(pl.proba(z, f) - p_true).mean()
    assert cal.nll(pl.proba(z, f), y) < cal.nll(ts.proba(z, f), y) - 0.01
    groups = r.integers(0, 4000, n)
    best, summ = cal.select_by_grouped_cv(z, y, f, groups, {})
    assert best in ("platt", "quadratic", "beta") and summ["global"]["brier"] > summ[best]["brier"]


def test_quadratic_helps_when_monotone_and_falls_back_when_not():
    r = np.random.default_rng(11)
    n = 60000
    y = (r.random(n) < 0.5).astype(int)
    z = np.where(y == 1, r.normal(1.0, 1.15, n), r.normal(-1.0, 1.0, n))   # unequal class variances
    f = _feats(n)
    pl, qd = cal.fit_calibrator("platt", z, y, f, {}), cal.fit_calibrator("quadratic", z, y, f, {})
    assert not qd.logistic.fell_back
    assert cal.nll(qd.proba(z, f), y) < cal.nll(pl.proba(z, f), y)
    # strongly unequal variances -> quadratic would reverse the ranking inside the range: must fall back
    z2 = np.where(y == 1, r.normal(1.0, 3.0, n), r.normal(-1.0, 1.0, n))
    qd2 = cal.fit_calibrator("quadratic", z2, y, f, {})
    grid = np.linspace(z2.min(), z2.max(), 400)
    assert (np.diff(qd2.proba(grid, f)) >= -1e-12).all()


def test_beta_calibration_is_monotone_and_reduces_to_platt_when_a_equals_b():
    r = np.random.default_rng(12)
    n = 30000
    zt = r.normal(0, 2, n)
    y = (r.random(n) < expit(zt)).astype(int)
    z = 3 * zt
    f = _feats(n)
    b = cal.fit_calibrator("beta", z, y, f, {})
    grid = np.linspace(-30, 30, 500)
    assert (np.diff(b.proba(grid, f)) >= -1e-12).all()
    assert b.beta.a >= 0 and b.beta.b >= 0
    assert cal.nll(b.proba(z, f), y) < cal.nll(expit(z), y)


def test_qats_recovers_quantile_dependent_temperature_and_preserves_decisions():
    r = np.random.default_rng(13)
    n = 80000
    z = r.normal(0, 3.0, n)
    q = np.interp(np.abs(z), np.sort(np.abs(z)), np.linspace(0, 1, n))
    T_true = 3.0 * (1 - q) + 1.0
    y = (r.random(n) < expit(z / T_true)).astype(int)
    f = _feats(n)
    qa = cal.fit_calibrator("qats", z, y, f, {})
    assert 2.0 < qa.qats.a < 4.2 and 0.6 < qa.qats.b < 1.5
    ts = cal.fit_calibrator("global", z, y, f, {})
    assert cal.nll(qa.proba(z, f), y) < cal.nll(ts.proba(z, f), y) - 0.005
    assert (np.sign(qa.proba(z, f) - 0.5) == np.sign(z)).all()    # accuracy-preserving by construction


@pytest.mark.parametrize("kind", ["global", "platt", "quadratic", "beta", "qats", "slice", "feature"])
def test_every_calibrator_json_roundtrip(kind, tmp_path):
    r = np.random.default_rng(14)
    n = 6000
    zt = r.normal(0, 2, n)
    y = (r.random(n) < expit(zt)).astype(int)
    z = 2.5 * zt + 0.5
    f = _feats(n)
    f["has_path"] = (r.random(n) < 0.5).astype(float)
    c = cal.fit_calibrator(kind, z, y, f, {}, **({"min_n": 100, "min_per_class": 10} if kind == "slice" else {}))
    p = tmp_path / "c.json"
    c.to_json(str(p))
    c2 = cal.Calibrator.from_json(str(p))
    assert c2.kind == kind
    assert np.allclose(c.proba(z, f), c2.proba(z, f), atol=1e-9)
