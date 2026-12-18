// Mirrors backend/app/probability.py (posterior, thresholds, decide). Used so the prior and
// strictness controls update the result instantly without re-uploading the image.
import type { AnalyzeResult, Verdict } from "../types";

const P_CLIP = 1e-3;
export const clip = (p: number) => Math.min(Math.max(p, P_CLIP), 1 - P_CLIP);
export const odds = (p: number) => p / (1 - p);
export const fromOdds = (o: number) => o / (1 + o);

export const posterior = (pCal: number, prior: number, calibPrior = 0.5) => {
  const pr = Math.min(Math.max(prior, 1e-6), 1 - 1e-6);
  return fromOdds((odds(clip(pCal)) / odds(calibPrior)) * odds(pr));
};

export const thresholds = (cAbs: number, cWrong = 10) => ({ tReal: cAbs / cWrong, tAi: 1 - cAbs / cWrong });

export interface Derived {
  posterior: number; lo: number; hi: number; verdict: Verdict; reasons: string[];
  priorOdds: number; lr: number; postOdds: number; tReal: number; tAi: number;
}

export function derive(r: AnalyzeResult, prior: number, cAbs: number): Derived | null {
  if (!r.calibrated || r.p_cal === undefined || !r.p_cal_ci) return null;
  const cp = r.calib_prior ?? 0.5;
  const { tReal, tAi } = thresholds(cAbs);
  const post = posterior(r.p_cal, prior, cp);
  const lo = posterior(r.p_cal_ci[0], prior, cp);
  const hi = posterior(r.p_cal_ci[1], prior, cp);
  const reasons: string[] = [];
  let verdict: Verdict = lo >= tAi ? "ai" : hi <= tReal ? "real" : "inconclusive";
  if (verdict === "inconclusive") reasons.push("evidence_not_decisive");
  if (r.flags?.unstable) { verdict = "inconclusive"; reasons.push("unstable_under_recompression"); }
  if (r.flags?.too_small) { verdict = "inconclusive"; reasons.push("image_too_small"); }
  return {
    posterior: post, lo, hi, verdict, reasons, tReal, tAi,
    priorOdds: odds(prior), lr: odds(clip(r.p_cal)) / odds(cp), postOdds: odds(post),
  };
}

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "n/a" : `${(x * 100).toFixed(d)}%`);
export const num = (x: number | null | undefined, d = 3) => (x == null ? "n/a" : x.toFixed(d));
