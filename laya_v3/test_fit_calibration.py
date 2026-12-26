import numpy as np
import pandas as pd
import tldextract
from scipy.special import expit

import calibration as cal
import fit_calibration as fc
import urlprep as up

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


def synth_npz(n, seed, alpha=3.0):
    r = np.random.default_rng(seed)
    urls, ys, zt = [], [], []
    for i in range(n):
        d = f"d{r.integers(0, n // 3)}"
        deep = r.random() < 0.6
        tld = r.choice(["com", "top", "xyz", "org"], p=[0.5, 0.2, 0.2, 0.1])
        path = f"/p{r.integers(0,99)}/x.php?q={r.integers(0,9999)}" if deep else "/"
        urls.append(f"https://{d}.{tld}{path}")
        z_true = r.normal(0, 2.2)
        ys.append(int(r.random() < expit(z_true)))
        zt.append(z_true)
    zt = np.array(zt)
    # over-confident, and worse on deep paths -> slice effect
    deep = np.array(["/p" in u for u in urls])
    z = np.where(deep, 4.0, 2.0) * zt
    logits = np.stack([-z / 2, z / 2], 1)
    return {"url": np.array(urls), "label": np.array(ys), "logits": logits}


def test_end_to_end_cli_logic(tmp_path):
    val, test = synth_npz(12000, 1), synth_npz(8000, 2)
    train_urls = pd.DataFrame({"url": synth_npz(5000, 3)["url"]})["url"].tolist()
    out = tmp_path / "cal.json"
    rep = fc.run(val, test, train_urls, max_fpr=0.05, max_fnr=0.10, alpha=0.1, out=str(out))
    assert rep["chosen"] in ("slice", "feature")
    t = rep["test"]
    assert t[rep["chosen"]]["ece_top"] < t["raw (T=1)"]["ece_top"] / 2
    assert t[rep["chosen"]]["nll"] < t["raw (T=1)"]["nll"]
    assert rep["conformal_coverage"]["phishing"] >= 0.9 - 0.03 and rep["conformal_coverage"]["legit"] >= 0.9 - 0.03
    c = cal.Calibrator.from_json(str(out))
    pred = c.predict(test["url"][:50], test["logits"][:50])
    assert set(pred) == {"p_phish", "decision_band", "decision_conformal"}
