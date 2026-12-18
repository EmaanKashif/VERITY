"""
Fit the calibrator on the CALIBRATION split, choose the method on DEV, and report
final numbers on the untouched TEST splits. Writes:
  artifacts/calibrator.json   used by the API
  artifacts/metrics.json      used by the Performance page
No number in metrics.json is typed by hand: all come from scores_*.csv.
  python -m ml.calibrate
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from app import canon
from app import probability as P
from ml import config as C


def read_scores(data, split):
    with open(data / f"scores_{split}.csv") as f:
        rows = list(csv.DictReader(f))
    d = {"z": np.array([float(r["logit"]) for r in rows]),
         "y": np.array([1 if r["label"] == "fake" else 0 for r in rows]),
         "model": np.array([r["model"] for r in rows])}
    if rows and "logit_jpeg75" in rows[0]:
        d["zj"] = np.array([float(r["logit_jpeg75"]) for r in rows])
        d["zr"] = np.array([float(r["logit_resize075"]) for r in rows])
    return d


def metric_block(p, y, B=500):
    d = {"auroc": P.auroc(p, y), "brier": P.brier(p, y), "ece": P.ece(p, y)}
    d.update(P.prf(p, y, 0.5))
    d["auroc_ci"] = P.bootstrap_ci(P.auroc, p, y, B)
    d["brier_ci"] = P.bootstrap_ci(P.brier, p, y, B)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.DATA)
    ap.add_argument("--out", type=Path, default=C.ARTIFACTS)
    ap.add_argument("--scale", type=float, default=1.0, help="only recorded in metadata")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    S = {s: read_scores(a.data, s) for s in C.SPLITS}
    cal_d, dev, evals = S["calibration"], S["dev"], {k: S[k] for k in ("dev", "testA", "testB")}

    # 1) fit both calibrators on calibration only, pick by dev Brier
    cands, selection = {}, {}
    for m in ("platt", "isotonic"):
        cands[m] = P.fit_calibrator(m, cal_d["z"], cal_d["y"], n_boot=200, seed=C.SEED)
        pd = cands[m].predict(dev["z"])
        selection[m] = {"brier": P.brier(pd, dev["y"]), "ece": P.ece(pd, dev["y"])}
    method = "isotonic" if selection["isotonic"]["brier"] < selection["platt"]["brier"] else "platt"
    cal = cands[method]
    print(f"method selection on dev: {json.dumps(selection)} -> {method}")

    # 2) stability threshold from dev perturbations (change in calibrated probability)
    robustness, tau = None, 0.15
    if "zj" in dev:
        p0 = cal.predict(dev["z"])
        d = np.maximum(np.abs(cal.predict(dev["zj"]) - p0), np.abs(cal.predict(dev["zr"]) - p0))
        tau = float(max(np.percentile(d, 95), 0.05))
        flagged = d > tau
        wrong = (p0 >= 0.5).astype(int) != dev["y"]
        robustness = {
            "n": int(len(d)), "tau": tau, "tau_percentile": 95, "flagged_fraction": float(flagged.mean()),
            "error_if_flagged": float(wrong[flagged].mean()) if flagged.any() else None,
            "error_if_not_flagged": float(wrong[~flagged].mean()) if (~flagged).any() else None,
            "auroc": {"original": P.auroc(dev["z"], dev["y"]), "jpeg75": P.auroc(dev["zj"], dev["y"]),
                      "resize075": P.auroc(dev["zr"], dev["y"])},
            "mean_abs_delta": {"jpeg75": float(np.abs(cal.predict(dev["zj"]) - p0).mean()),
                               "resize075": float(np.abs(cal.predict(dev["zr"]) - p0).mean())},
        }

    t_real, t_ai = P.thresholds(10.0, 2.0)
    (a.out / "calibrator.json").write_text(json.dumps({
        **cal.to_dict(), "stability_tau": tau, "n_calibration": int(len(cal_d["y"])),
        "created": datetime.now(timezone.utc).isoformat()}))

    # 3) evaluation
    splits, reliability, roc, selective, per_source, operating = {}, {}, {}, {}, {}, {}
    for name, d in evals.items():
        p_raw, p_cal = P.sigmoid(d["z"]), cal.predict(d["z"])
        y = d["y"]
        splits[name] = {"n": {"real": int((y == 0).sum()), "fake": int((y == 1).sum())},
                        "raw": metric_block(p_raw, y), "calibrated": metric_block(p_cal, y)}
        reliability[name] = {"raw": P.reliability(p_raw, y), "calibrated": P.reliability(p_cal, y)}
        roc[name] = P.roc_points(p_cal, y)
        selective[name] = P.selective_curve(p_cal, y)
        rows = []
        for src in sorted(set(d["model"])):
            for lab, yv in (("real", 0), ("fake", 1)):  # group by source AND class (Reddit has both)
                m = (d["model"] == src) & (y == yv)
                if m.sum() >= 5:
                    rows.append({"name": src or "(unknown)", "label": lab, "n": int(m.sum()),
                                 "rate_called_ai": float((p_cal[m] >= 0.5).mean())})
        per_source[name] = sorted(rows, key=lambda r: -r["n"])[:25]
        # operating point with the SAME decision code as the API (prior 0.5, balanced costs)
        res = [P.analyze_logit(cal, float(z), prior=0.5) for z in d["z"]]
        v = np.array([r["verdict"] for r in res])
        decided = v != "inconclusive"
        pred = (v == "ai").astype(int)
        n_dec = int(decided.sum())
        real_dec, fake_dec = decided & (y == 0), decided & (y == 1)
        operating[name] = {
            "abstain_rate": float(1 - decided.mean()), "n_decided": n_dec,
            "accuracy_on_decided": float((pred[decided] == y[decided]).mean()) if n_dec else None,
            "fpr_on_decided": float((pred[real_dec] == 1).mean()) if real_dec.any() else None,
            "fnr_on_decided": float((pred[fake_dec] == 0).mean()) if fake_dec.any() else None,
            "accuracy_if_forced": float(((p_cal >= 0.5).astype(int) == y).mean()),
        }

    # 4) score distributions + shift check (does P(score | class) transfer?)
    allz = np.concatenate([evals[k]["z"] for k in evals])
    edges = np.linspace(np.percentile(allz, 1), np.percentile(allz, 99), 25)
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()
    hist = {"bins": centers, "splits": {}}
    shift = {"real": {}, "fake": {}}
    for name, d in evals.items():
        hist["splits"][name] = {}
        for lab, yv in (("real", 0), ("fake", 1)):
            zz = np.clip(d["z"][d["y"] == yv], edges[0], edges[-1] - 1e-9)
            cnt, _ = np.histogram(zz, edges)
            hist["splits"][name][lab] = (cnt / max(1, cnt.sum())).tolist()
            if name != "dev":
                ref = cal_d["z"][cal_d["y"] == yv]
                cur = d["z"][d["y"] == yv]
                ks = ks_2samp(ref, cur)
                shift[lab][name] = {"ks": float(ks.statistic), "p_value": float(ks.pvalue),
                                    "mean_calibration": float(ref.mean()), "mean_split": float(cur.mean()),
                                    "n_calibration": int(len(ref)), "n_split": int(len(cur))}

    counts = {s: {"real": int((S[s]["y"] == 0).sum()), "fake": int((S[s]["y"] == 1).sum())} for s in C.SPLITS}
    metrics = {
        "meta": {"created": datetime.now(timezone.utc).isoformat(), "seed": C.SEED, "scale": a.scale,
                 "detector": {"repo": "OwensLab/commfor-model-384", "revision": "6076002bf0d9dd37537f965ee2f06f826c333b61"},
                 "dataset": {"repo": C.REPO, "revision": C.REVISION},
                 "method": method, "method_selection": selection, "calib_prior": cal.calib_prior,
                 "n": counts, "canonicalization": {"max_side": canon.MAX_SIDE, "jpeg_quality": canon.JPEG_QUALITY},
                 "thresholds": {"t_real": t_real, "t_ai": t_ai, "c_wrong": 10.0, "c_abs": 2.0}},
        "splits": splits, "operating_point": operating, "reliability": reliability, "roc": roc,
        "hist": hist, "selective": selective, "per_source": per_source, "shift": shift,
        "robustness": robustness,
    }
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    for k, v in splits.items():
        print(f"{k}: AUROC raw {v['raw']['auroc']:.3f} / cal {v['calibrated']['auroc']:.3f} | "
              f"Brier raw {v['raw']['brier']:.3f} -> cal {v['calibrated']['brier']:.3f} | "
              f"ECE raw {v['raw']['ece']:.3f} -> cal {v['calibrated']['ece']:.3f}")
    print(f"wrote {a.out / 'calibrator.json'} and {a.out / 'metrics.json'}")


if __name__ == "__main__":
    main()