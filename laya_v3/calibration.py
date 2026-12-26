"""calibration.py - post-hoc calibration and abstention for Laya. Works on dumped logits only
(no weights, no torch): numpy + scipy + scikit-learn.

Convention: z = logit_phish - logit_legit (the margin of the two option slots in order
[legitimate, phishing]); y in {0 (legit), 1 (phishing)}. p = sigmoid(z / T).

Calibrators (all preserve nothing but are cheap and serialisable to JSON):
  global   one temperature T
  slice    hierarchical per-slice T: has_path > length bin > TLD-frequency bucket > platform host,
           each slice shrunk toward its parent, falling back to the parent when a slice is too small
  feature  log T(x) = a + w.phi(x)  (phi = length, path/query, depth, host labels, platform, rare TLD, |margin|)
Decision layer on top:
  abstain  two thresholds (lo, hi) chosen on held-out domains for a target FPR / FNR
  conformal  class-conditional split conformal -> {legit}, {phishing}, or abstain
Selection between calibrators uses domain-grouped cross-validation (never random folds).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

import urlprep as up

LOG_T_MIN, LOG_T_MAX = math.log(0.05), math.log(50.0)


# ------------------------------------------------------------------ metrics
def margin_from_slots(logits_slots: np.ndarray) -> np.ndarray:
    """[N,2] slot logits in order [legitimate, phishing] -> phishing margin."""
    return logits_slots[:, 1] - logits_slots[:, 0]


def nll(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15, kind: str = "top") -> float:
    """kind='top': standard top-label ECE (confidence = max(p, 1-p), bins over [0.5, 1]).
    kind='pos': reliability of P(phishing) itself (bins over [0, 1])."""
    if kind == "top":
        conf = np.maximum(p, 1 - p)
        correct = ((p >= 0.5).astype(int) == y).astype(float)
        edges = np.linspace(0.5, 1.0, n_bins + 1)
    else:
        conf, correct = p, y.astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def tpr_at_fpr(p: np.ndarray, y: np.ndarray, fpr: float) -> float:
    f, t, _ = roc_curve(y, p)
    return float(np.interp(fpr, f, t))


def fpr_at_tpr(p: np.ndarray, y: np.ndarray, tpr: float) -> float:
    f, t, _ = roc_curve(y, p)
    return float(np.interp(tpr, t, f))


def metrics(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "nll": nll(p, y), "brier": brier(p, y),
        "ece_top": ece(p, y, kind="top"), "ece_pos": ece(p, y, kind="pos"),
        "auroc": float(roc_auc_score(y, p)) if both else float("nan"),
        "fpr@95tpr": fpr_at_tpr(p, y, 0.95) if both else float("nan"),
        "tpr@1%fpr": tpr_at_fpr(p, y, 0.01) if both else float("nan"),
    }


# ------------------------------------------------------------ temperature fits
def _nll_sum(z: np.ndarray, y: np.ndarray, T: float) -> float:
    t = 2.0 * y - 1.0
    return float(np.sum(np.logaddexp(0.0, -t * z / T)))


def fit_temperature(z: np.ndarray, y: np.ndarray, prior_logT: Optional[float] = None,
                    prior_weight: float = 0.0) -> float:
    """argmin_T sum NLL + 0.5*prior_weight*(log T - prior_logT)^2   (prior_weight ~ pseudo-samples)."""

    def obj(u: float) -> float:
        v = _nll_sum(z, y, math.exp(u))
        if prior_logT is not None and prior_weight > 0:
            v += 0.5 * prior_weight * (u - prior_logT) ** 2
        return v

    res = minimize_scalar(obj, bounds=(LOG_T_MIN, LOG_T_MAX), method="bounded", options={"xatol": 1e-5})
    return float(math.exp(res.x))


# ------------------------------------------------------------ slice features
TLD_COMMON, TLD_MID = 0.005, 0.0005
SLICE_DIMS = ["has_path", "len_bin", "tld_bucket", "platform"]  # general -> specific (nested prefixes)


def build_tld_freq(urls: Iterable[str], min_count: int = 5) -> Dict[str, float]:
    ext = up.get_extractor()
    cnt: Dict[str, int] = defaultdict(int)
    n = 0
    for u in urls:
        cnt[ext(up.canonicalize(u).host).suffix] += 1
        n += 1
    return {k: v / max(1, n) for k, v in cnt.items() if v >= min_count}


def cal_features(urls: Sequence[str], tld_freq: Dict[str, float]) -> Dict[str, np.ndarray]:
    ext = up.get_extractor()
    cols: Dict[str, List[float]] = defaultdict(list)
    for u in urls:
        f = up.url_features(u)
        c = up.canonicalize(u)
        fr = tld_freq.get(ext(c.host).suffix, 0.0)
        tb = 0 if fr >= TLD_COMMON else (1 if fr >= TLD_MID else 2)
        L = f["url_len"]
        cols["has_path"].append(int(f["has_path"]))
        cols["len_bin"].append(0 if L <= 40 else (1 if L <= 100 else 2))
        cols["tld_bucket"].append(tb)
        cols["platform"].append(int(f["is_platform_host"]))
        cols["log_len"].append(math.log1p(L))
        cols["has_query"].append(f["has_query"])
        cols["log_depth"].append(math.log1p(f["path_depth"]))
        cols["n_host_labels"].append(f["n_host_labels"])
        cols["tld_rare"].append(float(tb == 2))
    return {k: np.asarray(v) for k, v in cols.items()}


PHI_COLS = ["log_len", "has_path", "has_query", "log_depth", "n_host_labels", "platform", "tld_rare"]


# ------------------------------------------------------- hierarchical slice T
class HierarchicalTemperature:
    def __init__(self, dims: Sequence[str] = tuple(SLICE_DIMS), min_n: int = 300,
                 min_per_class: int = 30, prior_weight: float = 100.0):
        self.dims, self.min_n, self.min_per_class, self.prior_weight = list(dims), min_n, min_per_class, prior_weight
        self.T_global = 1.0
        self.tables: List[Dict[Tuple[int, ...], float]] = []

    def _keys(self, feats: Dict[str, np.ndarray], depth: int) -> List[Tuple[int, ...]]:
        return list(zip(*[feats[d].astype(int) for d in self.dims[:depth]]))

    def fit(self, z: np.ndarray, y: np.ndarray, feats: Dict[str, np.ndarray]) -> "HierarchicalTemperature":
        self.T_global = fit_temperature(z, y)
        self.tables = []
        for depth in range(1, len(self.dims) + 1):
            groups: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
            for i, k in enumerate(self._keys(feats, depth)):
                groups[k].append(i)
            tab: Dict[Tuple[int, ...], float] = {}
            for k, idx in groups.items():
                idx_a = np.asarray(idx)
                yy = y[idx_a]
                if len(idx_a) < self.min_n or min((yy == 0).sum(), (yy == 1).sum()) < self.min_per_class:
                    continue
                parent = self._lookup(k[:-1]) if depth > 1 else self.T_global
                tab[k] = fit_temperature(z[idx_a], yy, math.log(parent), self.prior_weight)
            self.tables.append(tab)
        return self

    def _lookup(self, key: Tuple[int, ...]) -> float:
        for depth in range(len(key), 0, -1):
            t = self.tables[depth - 1].get(key[:depth]) if depth - 1 < len(self.tables) else None
            if t is not None:
                return t
        return self.T_global

    def temperatures(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        keys = self._keys(feats, len(self.dims))
        cache: Dict[Tuple[int, ...], float] = {}
        out = np.empty(len(keys))
        for i, k in enumerate(keys):
            if k not in cache:
                cache[k] = self._lookup(k)
            out[i] = cache[k]
        return out

    def to_dict(self) -> dict:
        return {"dims": self.dims, "T_global": self.T_global, "min_n": self.min_n,
                "min_per_class": self.min_per_class, "prior_weight": self.prior_weight,
                "tables": [[{"key": [int(i) for i in k], "T": float(v)} for k, v in tab.items()] for tab in self.tables]}

    @classmethod
    def from_dict(cls, d: dict) -> "HierarchicalTemperature":
        o = cls(d["dims"], d["min_n"], d["min_per_class"], d["prior_weight"])
        o.T_global = d["T_global"]
        o.tables = [{tuple(e["key"]): e["T"] for e in tab} for tab in d["tables"]]
        return o


# ------------------------------------------------- feature-conditioned T
class FeatureTemperature:
    """log T(x) = a + w . phi(x), phi standardised [PHI_COLS..., |margin|]. Ridge on w."""

    def __init__(self, l2: float = 1.0):
        self.l2, self.a, self.w, self.mu, self.sd = l2, 0.0, None, None, None

    def _phi(self, z: np.ndarray, feats: Dict[str, np.ndarray]) -> np.ndarray:
        cols = [feats[c].astype(float) for c in PHI_COLS] + [np.log1p(np.abs(z))]
        return np.stack(cols, axis=1)

    def _obj(self, theta: np.ndarray, z, y, P):
        a, w = theta[0], theta[1:]
        u = np.clip(a + P @ w, LOG_T_MIN, LOG_T_MAX)
        s = z * np.exp(-u)
        t = 2.0 * y - 1.0
        f = np.sum(np.logaddexp(0.0, -t * s)) + 0.5 * self.l2 * float(w @ w)
        dnll_du = t * expit(-t * s) * s
        ga = dnll_du.sum()
        gw = P.T @ dnll_du + self.l2 * w
        return f, np.concatenate([[ga], gw])

    def fit(self, z: np.ndarray, y: np.ndarray, feats: Dict[str, np.ndarray]) -> "FeatureTemperature":
        P = self._phi(z, feats)
        self.mu, self.sd = P.mean(0), P.std(0) + 1e-6
        P = (P - self.mu) / self.sd
        a0 = math.log(fit_temperature(z, y))
        theta0 = np.concatenate([[a0], np.zeros(P.shape[1])])
        res = minimize(self._obj, theta0, args=(z, y, P), jac=True, method="L-BFGS-B")
        self.a, self.w = float(res.x[0]), res.x[1:]
        return self

    def temperatures(self, z: np.ndarray, feats: Dict[str, np.ndarray]) -> np.ndarray:
        P = (self._phi(z, feats) - self.mu) / self.sd
        return np.exp(np.clip(self.a + P @ self.w, LOG_T_MIN, LOG_T_MAX))

    def to_dict(self) -> dict:
        return {"l2": self.l2, "a": self.a, "w": self.w.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "phi": PHI_COLS + ["log1p_abs_margin"]}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureTemperature":
        o = cls(d["l2"])
        o.a, o.w, o.mu, o.sd = d["a"], np.asarray(d["w"]), np.asarray(d["mu"]), np.asarray(d["sd"])
        return o



# ---------------------------------------------- logistic family (CalArena 2026 winners)
def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


class LogisticCalibration:
    """sigmoid(beta + alpha*u [+ gamma*u^2]), u = z / s.  degree=1 is Platt-on-logits (scale AND shift,
    i.e. it also fixes a prior/bias shift that pure temperature scaling cannot); degree=2 is quadratic scaling.
    Quadratic is not monotone in general: if it would reverse the ordering inside the (extended) calibration
    range it falls back to degree 1."""

    def __init__(self, degree: int = 1, l2: float = 1e-4):
        self.degree, self.l2 = degree, l2
        self.s, self.beta, self.alpha, self.gamma, self.fell_back = 1.0, 0.0, 1.0, 0.0, False
        self.lo, self.hi = -np.inf, np.inf  # quadratic only: inputs are clamped to the calibrated range (+10%)

    def _fit_deg(self, u: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
        X = np.stack([np.ones_like(u), u] + ([u * u] if degree == 2 else []), axis=1)

        def obj(w):
            lg = X @ w
            f = float(np.sum(_softplus(lg) - y * lg) + 0.5 * self.l2 * (w[1:] @ w[1:]))
            g = X.T @ (expit(lg) - y) + self.l2 * np.concatenate([[0.0], w[1:]])
            return f, g

        w0 = np.zeros(X.shape[1])
        w0[1] = 1.0
        return minimize(obj, w0, jac=True, method="L-BFGS-B").x

    def fit(self, z: np.ndarray, y: np.ndarray) -> "LogisticCalibration":
        self.s = float(np.std(z)) + 1e-9
        u = z / self.s
        w = self._fit_deg(u, y, self.degree)
        if self.degree == 2:
            rng_ = z.max() - z.min()
            self.lo, self.hi = float(z.min() - 0.1 * rng_), float(z.max() + 0.1 * rng_)
            d = lambda x: w[1] + 2 * w[2] * x
            if d(self.lo / self.s) < 0 or d(self.hi / self.s) < 0:  # would reverse ranking in range: use affine
                w, self.degree, self.fell_back = self._fit_deg(u, y, 1), 1, True
                self.lo, self.hi = -np.inf, np.inf
        self.beta, self.alpha = float(w[0]), float(w[1])
        self.gamma = float(w[2]) if self.degree == 2 else 0.0
        return self

    def logit(self, z: np.ndarray) -> np.ndarray:
        u = (np.clip(z, self.lo, self.hi) if self.degree == 2 else z) / self.s
        return self.beta + self.alpha * u + self.gamma * u * u

    def to_dict(self) -> dict:
        return {"degree": self.degree, "s": self.s, "beta": self.beta, "alpha": self.alpha, "gamma": self.gamma,
                "fell_back": self.fell_back,
                "lo": None if np.isinf(self.lo) else self.lo, "hi": None if np.isinf(self.hi) else self.hi}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticCalibration":
        o = cls(d["degree"])
        o.s, o.beta, o.alpha, o.gamma, o.fell_back = d["s"], d["beta"], d["alpha"], d["gamma"], d.get("fell_back", False)
        o.lo = -np.inf if d.get("lo") is None else d["lo"]
        o.hi = np.inf if d.get("hi") is None else d["hi"]
        return o


class BetaCalibration:
    """Beta calibration: sigmoid(a*log p - b*log(1-p) + c), a,b >= 0 (monotone). a=b recovers Platt-on-logits."""

    def __init__(self):
        self.a, self.b, self.c = 1.0, 1.0, 0.0

    def fit(self, z: np.ndarray, y: np.ndarray) -> "BetaCalibration":
        sp_neg, sp_pos = _softplus(-z), _softplus(z)  # -log p, -log(1-p)

        def obj(w):
            a, b, c = w
            lg = -a * sp_neg + b * sp_pos + c
            f = float(np.sum(_softplus(lg) - y * lg))
            r = expit(lg) - y
            return f, np.array([np.sum(r * -sp_neg), np.sum(r * sp_pos), np.sum(r)])

        res = minimize(obj, np.array([1.0, 1.0, 0.0]), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, None), (0.0, None), (None, None)])
        self.a, self.b, self.c = (float(v) for v in res.x)
        return self

    def logit(self, z: np.ndarray) -> np.ndarray:
        return -self.a * _softplus(-z) + self.b * _softplus(z) + self.c

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "c": self.c}

    @classmethod
    def from_dict(cls, d: dict) -> "BetaCalibration":
        o = cls()
        o.a, o.b, o.c = d["a"], d["b"], d["c"]
        return o


class QuantileAdaptiveTemperature:
    """QaTS (Chakraborty et al., 2026): T(x) = a*(1 - q(x)) + b with q = empirical quantile of the prediction's
    confidence among the calibration set, a,b > 0. Rank-based, accuracy-preserving (T > 0)."""

    K = 513

    def __init__(self):
        self.knots = np.linspace(0, 1, self.K)
        self.a, self.b = 0.0, 1.0

    def _q(self, z: np.ndarray) -> np.ndarray:
        return np.interp(np.abs(z), self.knots_z, np.linspace(0.0, 1.0, self.K))

    def fit(self, z: np.ndarray, y: np.ndarray) -> "QuantileAdaptiveTemperature":
        self.knots_z = np.quantile(np.abs(z), np.linspace(0.0, 1.0, self.K))
        q = self._q(z)
        t = 2.0 * y - 1.0

        def obj(w):
            a, b = w
            T = a * (1 - q) + b
            s = z / T
            f = float(np.sum(np.logaddexp(0.0, -t * s)))
            dT = t * expit(-t * s) * z / T ** 2
            return f, np.array([np.sum(dT * (1 - q)), np.sum(dT)])

        T0 = fit_temperature(z, y)
        res = minimize(obj, np.array([1e-2, T0]), jac=True, method="L-BFGS-B", bounds=[(1e-3, 50.0), (1e-3, 50.0)])
        self.a, self.b = float(res.x[0]), float(res.x[1])
        return self

    def temperatures(self, z: np.ndarray) -> np.ndarray:
        return self.a * (1 - self._q(z)) + self.b

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "knots_z": self.knots_z.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "QuantileAdaptiveTemperature":
        o = cls()
        o.a, o.b, o.knots_z = d["a"], d["b"], np.asarray(d["knots_z"])
        return o


# --------------------------------------------------- abstain + conformal
def fit_abstain(p: np.ndarray, y: np.ndarray, max_fpr: float = 0.01, max_fnr: float = 0.05) -> Dict[str, float]:
    """Alert 'phishing' only above hi (benign FPR <= max_fpr); call 'legit' only below lo
    (phishing FNR <= max_fnr); everything between goes to review."""
    hi = float(np.quantile(p[y == 0], 1 - max_fpr))
    lo = float(np.quantile(p[y == 1], max_fnr))
    ok = lo < hi
    if not ok:  # targets unattainable simultaneously: single threshold, no review band
        lo = hi = (lo + hi) / 2
    return {"lo": lo, "hi": hi, "targets_attainable": bool(ok), "max_fpr": max_fpr, "max_fnr": max_fnr}


def abstain_decisions(p: np.ndarray, band: Dict[str, float]) -> np.ndarray:
    """1 = phishing, 0 = legit, -1 = review."""
    out = np.full(len(p), -1, dtype=int)
    out[p > band["hi"]] = 1
    out[p < band["lo"]] = 0
    if not band.get("targets_attainable", True):
        out = (p >= band["hi"]).astype(int)
    return out


def fit_conformal(p: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    """Class-conditional split conformal: include class k in the set iff 1 - p(k) <= q_k."""
    q = {}
    for k, pk in ((0, 1 - p), (1, p)):
        s = np.sort(1.0 - pk[y == k])
        n = len(s)
        r = min(n, int(math.ceil((n + 1) * (1 - alpha))))
        q[f"q{k}"] = float(s[r - 1])
    q["alpha"] = alpha
    return q


def conformal_sets(p: np.ndarray, cf: Dict[str, float]) -> np.ndarray:
    """Returns decisions: 1 phishing, 0 legit, -1 review (both classes or neither plausible)."""
    in1 = (1 - p) <= cf["q1"]
    in0 = p <= cf["q0"]
    out = np.full(len(p), -1, dtype=int)
    out[in1 & ~in0] = 1
    out[in0 & ~in1] = 0
    return out


def decision_report(dec: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    decided = dec >= 0
    d = dec[decided]
    yy = y[decided]
    return {
        "coverage": float(decided.mean()),
        "review_rate": float(1 - decided.mean()),
        "fpr_on_decided": float(((d == 1) & (yy == 0)).sum() / max(1, (y == 0).sum())),
        "fnr_on_decided": float(((d == 0) & (yy == 1)).sum() / max(1, (y == 1).sum())),
        "accuracy_on_decided": float((d == yy).mean()) if decided.any() else float("nan"),
    }


# ------------------------------------------------------------- calibrator
# simplest first: ties in the CV metric go to the earlier entry
DEFAULT_KINDS = ("global", "platt", "quadratic", "beta", "qats", "slice", "feature")

@dataclass
class Calibrator:
    kind: str = "global"  # global | slice | feature
    T_global: float = 1.0
    slice_model: Optional[HierarchicalTemperature] = None
    feature_model: Optional[FeatureTemperature] = None
    logistic: Optional[LogisticCalibration] = None
    beta: Optional[BetaCalibration] = None
    qats: Optional[QuantileAdaptiveTemperature] = None
    tld_freq: Dict[str, float] = field(default_factory=dict)
    band: Optional[Dict[str, float]] = None
    conformal: Optional[Dict[str, float]] = None

    def temperatures(self, z: np.ndarray, feats: Dict[str, np.ndarray]) -> np.ndarray:
        if self.kind == "slice" and self.slice_model is not None:
            return self.slice_model.temperatures(feats)
        if self.kind == "feature" and self.feature_model is not None:
            return self.feature_model.temperatures(z, feats)
        return np.full(len(z), self.T_global)

    def proba(self, z: np.ndarray, feats: Dict[str, np.ndarray]) -> np.ndarray:
        if self.kind in ("platt", "quadratic") and self.logistic is not None:
            return expit(self.logistic.logit(z))
        if self.kind == "beta" and self.beta is not None:
            return expit(self.beta.logit(z))
        if self.kind == "qats" and self.qats is not None:
            return expit(z / self.qats.temperatures(z))
        return expit(z / self.temperatures(z, feats))

    def predict(self, urls: Sequence[str], logits_slots: np.ndarray) -> Dict[str, np.ndarray]:
        z = margin_from_slots(np.asarray(logits_slots, dtype=float))
        feats = cal_features(urls, self.tld_freq)
        p = self.proba(z, feats)
        out = {"p_phish": p}
        if self.band:
            out["decision_band"] = abstain_decisions(p, self.band)
        if self.conformal:
            out["decision_conformal"] = conformal_sets(p, self.conformal)
        return out

    def to_json(self, path: str) -> None:
        d = {"kind": self.kind, "T_global": self.T_global, "tld_freq": self.tld_freq, "band": self.band,
             "conformal": self.conformal,
             "slice": self.slice_model.to_dict() if self.slice_model else None,
             "feature": self.feature_model.to_dict() if self.feature_model else None,
             "logistic": self.logistic.to_dict() if self.logistic else None,
             "beta": self.beta.to_dict() if self.beta else None,
             "qats": self.qats.to_dict() if self.qats else None}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def from_json(cls, path: str) -> "Calibrator":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["kind"], d["T_global"],
                   HierarchicalTemperature.from_dict(d["slice"]) if d.get("slice") else None,
                   FeatureTemperature.from_dict(d["feature"]) if d.get("feature") else None,
                   LogisticCalibration.from_dict(d["logistic"]) if d.get("logistic") else None,
                   BetaCalibration.from_dict(d["beta"]) if d.get("beta") else None,
                   QuantileAdaptiveTemperature.from_dict(d["qats"]) if d.get("qats") else None,
                   d.get("tld_freq", {}), d.get("band"), d.get("conformal"))


def fit_calibrator(kind: str, z: np.ndarray, y: np.ndarray, feats: Dict[str, np.ndarray],
                   tld_freq: Dict[str, float], **kw) -> Calibrator:
    cal = Calibrator(kind=kind, T_global=fit_temperature(z, y), tld_freq=tld_freq)
    if kind == "slice":
        cal.slice_model = HierarchicalTemperature(**kw).fit(z, y, feats)
    elif kind == "feature":
        cal.feature_model = FeatureTemperature(**kw).fit(z, y, feats)
    elif kind in ("platt", "quadratic"):
        cal.logistic = LogisticCalibration(1 if kind == "platt" else 2, **kw).fit(z, y)
    elif kind == "beta":
        cal.beta = BetaCalibration().fit(z, y)
    elif kind == "qats":
        cal.qats = QuantileAdaptiveTemperature().fit(z, y)
    elif kind != "global":
        raise ValueError(f"unknown calibrator kind {kind!r}")
    return cal


def select_by_grouped_cv(z: np.ndarray, y: np.ndarray, feats: Dict[str, np.ndarray], groups: Sequence,
                         tld_freq: Dict[str, float], kinds: Sequence[str] = None,
                         n_splits: int = 5, metric: str = "brier") -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Domain-grouped CV on the calibration set. Lower metric wins (Brier by default: CalArena's primary metric,
    it also penalises calibrators that destroy ranking); ties go to the simpler model (earlier in kinds)."""
    kinds = tuple(kinds or DEFAULT_KINDS)
    from sklearn.model_selection import GroupKFold

    res: Dict[str, List[Dict[str, float]]] = {k: [] for k in kinds}
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(z, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        ftr = {k: v[tr] for k, v in feats.items()}
        fte = {k: v[te] for k, v in feats.items()}
        for kind in kinds:
            cal = fit_calibrator(kind, z[tr], y[tr], ftr, tld_freq)
            res[kind].append(metrics(cal.proba(z[te], fte), y[te]))
    summary = {k: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for k, rs in res.items() if rs}
    order = {k: i for i, k in enumerate(kinds)}
    best = min(summary, key=lambda k: (round(summary[k][metric], 5), order[k]))
    return best, summary
