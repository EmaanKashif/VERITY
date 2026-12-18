import numpy as np
import pytest

from app import probability as P


def synth(n=4000, sep=2.0, scale=3.0, seed=0):
    """Overconfident detector: logits are `scale` times too large for the true separation."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    z = scale * (rng.normal(0, 1, n) + sep * (y - 0.5))
    return z, y


def test_bayes_prior_shift_worked_example():
    # p=0.9 at a 50/50 calibration mix -> LR 9; prior 10% -> prior odds 1/9 -> posterior 50%
    assert P.posterior(0.9, 0.1, 0.5) == pytest.approx(0.5, abs=1e-9)
    assert P.posterior(0.9, 0.5, 0.5) == pytest.approx(0.9, abs=1e-9)


def test_posterior_monotone_in_prior_and_p():
    assert P.posterior(0.7, 0.2) < P.posterior(0.7, 0.6)
    assert P.posterior(0.6, 0.3) < P.posterior(0.8, 0.3)


def test_prior_shift_respects_calibration_mix():
    # if calibration had 20% AI, p=0.2 carries LR=1, so the posterior equals the prior
    assert P.posterior(0.2, 0.37, 0.2) == pytest.approx(0.37, abs=1e-9)


def test_thresholds():
    assert P.thresholds(10, 2) == pytest.approx((0.2, 0.8))
    with pytest.raises(ValueError):
        P.thresholds(10, 6)


def test_decide_needs_whole_interval():
    assert P.decide(0.85, 0.95, 0.2, 0.8) == "ai"
    assert P.decide(0.75, 0.95, 0.2, 0.8) == "inconclusive"  # interval crosses threshold
    assert P.decide(0.02, 0.15, 0.2, 0.8) == "real"


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_fixes_overconfidence(method):
    z, y = synth()
    zc, yc, zt, yt = z[:2000], y[:2000], z[2000:], y[2000:]
    cal = P.fit_calibrator(method, zc, yc, n_boot=30)
    raw, fixed = P.sigmoid(zt), cal.predict(zt)
    assert P.brier(fixed, yt) < P.brier(raw, yt)
    assert P.ece(fixed, yt) < P.ece(raw, yt)
    assert P.ece(fixed, yt) < 0.05
    # ranking metric is unchanged by Platt (monotone) and nearly so by isotonic
    assert abs(P.auroc(fixed, yt) - P.auroc(raw, yt)) < 0.01


def test_calibrator_json_roundtrip():
    z, y = synth(1000)
    cal = P.fit_calibrator("isotonic", z, y, n_boot=5)
    again = P.Calibrator.from_dict(cal.to_dict())
    assert np.allclose(cal.predict(z[:50]), again.predict(z[:50]))


def test_ece_perfect_and_worst():
    y = np.array([0, 1] * 500)
    assert P.ece(np.where(y == 1, 0.999, 0.001), y) < 0.01
    assert P.ece(np.where(y == 1, 0.001, 0.999), y) > 0.9


def test_selective_curve_error_falls_with_coverage_reduction():
    z, y = synth(3000, sep=1.0, scale=1.0)
    p = P.sigmoid(z)
    c = P.selective_curve(p, y)
    assert c[0]["error"] <= c[-1]["error"]
    assert c[-1]["coverage"] == pytest.approx(1.0)


def test_analyze_logit_abstains_in_the_middle_and_flags_instability():
    z, y = synth(2000, sep=2.0, scale=1.0)
    cal = P.fit_calibrator("platt", z, y, n_boot=50)
    mid = P.analyze_logit(cal, 0.0)
    assert mid["verdict"] == "inconclusive" and "evidence_not_decisive" in mid["reasons"]
    hi = P.analyze_logit(cal, 6.0)
    assert hi["verdict"] == "ai"
    unstable = P.analyze_logit(cal, 6.0, z_perturbed={"jpeg75": -6.0}, tau=0.2)
    assert unstable["verdict"] == "inconclusive" and unstable["flags"]["unstable"]
    assert P.analyze_logit(cal, 6.0, too_small=True)["verdict"] == "inconclusive"
    # a strong prior against AI should lower the posterior
    assert P.analyze_logit(cal, 2.0, prior=0.05)["posterior"] < P.analyze_logit(cal, 2.0, prior=0.5)["posterior"]
