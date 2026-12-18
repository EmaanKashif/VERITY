"""
VERITY probability engine (no torch dependency, fully unit-tested).

raw detector logit z  --calibrate-->  p_cal = P(AI | z) under the calibration mix
p_cal --Bayes prior shift--> posterior for the user's own prior
posterior interval (bootstrap of the calibrator) --> decision with abstention
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

P_CLIP = 1e-3  # keeps odds finite (isotonic can output exactly 0 or 1)


def sigmoid(z):
    z = np.asarray(z, float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def clip_p(p):
    return np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)


def odds(p):
    p = np.asarray(p, float)
    return p / (1 - p)


def from_odds(o):
    o = np.asarray(o, float)
    return o / (1 + o)


# ----------------------------------------------------------------- Bayes
def posterior(p_cal, prior, calib_prior=0.5):
    """
    Prior shift. The calibrator was fitted where P(AI) = calib_prior, so
        LR = odds(p_cal) / odds(calib_prior)
    is the likelihood ratio of the score, and
        posterior odds = LR * odds(prior).
    Valid only if P(score | class) is the same in the user's setting (checked
    in the Performance page as a distribution-shift analysis).
    """
    prior = min(max(float(prior), 1e-6), 1 - 1e-6)
    lr = odds(clip_p(p_cal)) / odds(calib_prior)
    return from_odds(lr * odds(prior))


# ------------------------------------------------------------ calibration
def fit_params(method: str, z, y) -> dict:
    z = np.asarray(z, float)
    y = np.asarray(y, int)
    if method == "platt":
        lr = LogisticRegression(C=10.0, max_iter=2000).fit(z.reshape(-1, 1), y)
        return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(z, y)
        return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    raise ValueError(method)


@dataclass
class Calibrator:
    method: str
    params: dict
    calib_prior: float = 0.5
    boot: list = field(default_factory=list)

    @staticmethod
    def _apply(method, params, z):
        z = np.asarray(z, float)
        if method == "platt":
            return clip_p(sigmoid(params["a"] * z + params["b"]))
        return clip_p(np.interp(z, params["x"], params["y"]))

    def predict(self, z):
        return self._apply(self.method, self.params, z)

    def predict_boot(self, z):
        if not self.boot:
            return np.asarray(self.predict(z))[None]
        return np.array([self._apply(self.method, b, z) for b in self.boot])

    def to_dict(self):
        return {"method": self.method, "params": self.params,
                "calib_prior": self.calib_prior, "boot": self.boot}

    @classmethod
    def from_dict(cls, d):
        return cls(d["method"], d["params"], d.get("calib_prior", 0.5), d.get("boot", []))


def fit_calibrator(method, z, y, n_boot=200, seed=0) -> Calibrator:
    z = np.asarray(z, float)
    y = np.asarray(y, int)
    params = fit_params(method, z, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(z), len(z))
        if y[idx].min() == y[idx].max():
            continue
        boot.append(fit_params(method, z[idx], y[idx]))
    return Calibrator(method, params, float(y.mean()), boot)


# ---------------------------------------------------------------- metrics
def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def reliability(p, y, n_bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append({"conf": float(p[m].mean()), "acc": float(y[m].mean()), "n": int(m.sum())})
    return out


def ece(p, y, n_bins=10):
    bins = reliability(p, y, n_bins)
    n = sum(b["n"] for b in bins)
    return float(sum(b["n"] / n * abs(b["acc"] - b["conf"]) for b in bins))


def auroc(p, y):
    return float(roc_auc_score(y, p))


def prf(p, y, thr=0.5):
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    div = lambda a, b: float(a / b) if b else None  # noqa: E731
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
    return {"precision": precision, "recall": recall, "f1": float(f1),
            "fpr": div(fp, fp + tn), "accuracy": float((tp + tn) / len(y)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def roc_points(p, y, max_pts=80):
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > max_pts:
        keep = np.unique(np.linspace(0, len(fpr) - 1, max_pts).astype(int))
        fpr, tpr = fpr[keep], tpr[keep]
    return [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr, tpr)]


def selective_curve(p, y, n=20):
    """Error rate among the most confident fraction of predictions."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    order = np.argsort(-np.abs(p - 0.5))
    wrong = ((p >= 0.5).astype(int) != y)[order]
    out = []
    for frac in np.linspace(0.1, 1.0, n):
        k = max(1, int(round(frac * len(p))))
        out.append({"coverage": float(k / len(p)), "error": float(wrong[:k].mean())})
    return out


def bootstrap_ci(fn, p, y, B=500, seed=0, alpha=0.05):
    p, y = np.asarray(p, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(p[idx], y[idx]))
    return [float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))]


# --------------------------------------------------------------- decision
def thresholds(c_wrong=10.0, c_abs=2.0):
    """
    Expected-cost decision. Labelling AI costs (1-p)*c_wrong, labelling real
    costs p*c_wrong, abstaining costs c_abs. Hence:
        call AI   if posterior >= 1 - c_abs/c_wrong
        call real if posterior <=     c_abs/c_wrong
        otherwise abstain.
    """
    t_real, t_ai = c_abs / c_wrong, 1 - c_abs / c_wrong
    if not (0 < t_real < t_ai < 1):
        raise ValueError("abstain cost must be below half of the wrong-call cost")
    return float(t_real), float(t_ai)


def decide(lo, hi, t_real, t_ai):
    """Decide only if the WHOLE interval clears a threshold."""
    if lo >= t_ai:
        return "ai"
    if hi <= t_real:
        return "real"
    return "inconclusive"


def analyze_logit(cal: Calibrator, z, prior=0.5, c_abs=2.0, c_wrong=10.0,
                  z_perturbed=None, tau=None, too_small=False):
    t_real, t_ai = thresholds(c_wrong, c_abs)
    p = float(cal.predict(z))
    pb = cal.predict_boot(z)
    lo_p = float(min(np.percentile(pb, 5), p))
    hi_p = float(max(np.percentile(pb, 95), p))
    post = float(posterior(p, prior, cal.calib_prior))
    lo = float(posterior(lo_p, prior, cal.calib_prior))
    hi = float(posterior(hi_p, prior, cal.calib_prior))

    reasons = []
    verdict = decide(lo, hi, t_real, t_ai)
    if verdict == "inconclusive":
        reasons.append("evidence_not_decisive")

    stability = None
    unstable = False
    if z_perturbed:
        deltas = {k: float(abs(cal.predict(v) - p)) for k, v in z_perturbed.items()}
        mx = max(deltas.values())
        unstable = tau is not None and mx > tau
        stability = {"ran": True, "deltas": deltas, "max_abs_delta": mx,
                     "tau": tau, "unstable": bool(unstable)}
        if unstable:
            verdict = "inconclusive"
            reasons.append("unstable_under_recompression")
    if too_small:
        verdict = "inconclusive"
        reasons.append("image_too_small")

    return {
        "method": cal.method,
        "p_cal": p, "p_cal_ci": [lo_p, hi_p], "calib_prior": cal.calib_prior,
        "prior": float(prior), "posterior": post, "posterior_ci": [lo, hi],
        "odds": {"prior": float(odds(prior)),
                 "likelihood_ratio": float(odds(clip_p(p)) / odds(cal.calib_prior)),
                 "posterior": float(odds(post))},
        "thresholds": {"t_real": t_real, "t_ai": t_ai, "c_abs": c_abs, "c_wrong": c_wrong},
        "verdict": verdict, "reasons": reasons,
        "flags": {"unstable": bool(unstable), "too_small": bool(too_small)},
        "stability": stability,
    }
