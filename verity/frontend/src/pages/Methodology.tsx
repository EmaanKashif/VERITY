import { useEffect, useState } from "react";
import { AlertOctagon, Database, FlaskConical, Layers, Scale } from "lucide-react";
import { getMetrics } from "../lib/api";
import type { Metrics } from "../types";
import { Callout, Card, Code, Title } from "../components/ui";

export default function Methodology() {
  const [m, setM] = useState<Metrics | null>(null);
  useEffect(() => { getMetrics().then(setM).catch(() => setM(null)); }, []);
  const n = m?.meta.n;
  const cnt = (k: string) => (n?.[k] ? `${n[k].real + n[k].fake}` : "—");

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-100">Methodology and limitations</h2>
        <p className="mt-1 text-sm text-slate-500">What VERITY computes, what it assumes, and where it can be wrong.</p>
      </div>

      <Card>
        <Title icon={<Layers size={16} />}>Pipeline</Title>
        <Code>{`image → canonicalise (upright, RGB, ≤1536 px, JPEG q92)
      → detector (ViT-S/16 @384) → raw logit z
      → calibrator (Platt or isotonic, fitted on held-out data) → p
      → Bayes prior shift → posterior probability of AI
      → bootstrap interval + stability check → decide / abstain`}</Code>
        <p className="mt-3 text-sm leading-relaxed text-slate-400">
          Detector: Community Forensics ViT-S/16 (MIT licence), pretrained by its authors on images from thousands of generators. VERITY does not
          train or fine-tune it; the project's contribution is everything after the logit.
        </p>
      </Card>

      <Card>
        <Title icon={<Database size={16} />}>Data and leakage control</Title>
        <p className="text-sm leading-relaxed text-slate-400">
          Dataset: OpenFake v2.0, with a streamed, class-balanced sample. Every split uses different images, and the sampler checks that no row ID appears twice.
        </p>
        <table className="mt-3 w-full text-sm">
          <thead><tr className="text-left text-xs text-slate-500"><th className="pb-2">Split</th><th className="pb-2">Source</th><th className="pb-2">Used for</th><th className="pb-2 text-right">Images</th></tr></thead>
          <tbody className="text-slate-300">
            {[
              ["Calibration", "core/validation", "fit the probability mapping", cnt("calibration")],
              ["Development", "core/validation (disjoint)", "choose method, stability limit", cnt("dev")],
              ["Test A", "core/test", "unseen generators and unseen real sources", cnt("testA")],
              ["Test B", "reddit/test", "in-the-wild images", cnt("testB")],
            ].map((r) => (
              <tr key={r[0]} className="border-t border-navy-700">
                <td className="py-2 font-medium text-slate-200">{r[0]}</td><td className="font-mono text-xs">{r[1]}</td>
                <td>{r[2]}</td><td className="text-right font-mono">{r[3]}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs leading-relaxed text-slate-500">
          Every image is re-encoded to JPEG q92 before scoring (in the pipeline and in the live app), so file format cannot act as a shortcut.
          The detector's own training data (Community Forensics) is not OpenFake, but it may overlap with web sources such as LAION; Test A uses
          different real sources (DOCCI, ImageNet) and generators held out of OpenFake's training split, not necessarily unseen by the detector.
        </p>
      </Card>

      <Card>
        <Title icon={<Scale size={16} />}>Probability engine</Title>
        <div className="space-y-4 text-sm leading-relaxed text-slate-400">
          <div>
            <div className="font-medium text-slate-100">1. Raw score ≠ probability</div>
            The detector emits a logit z. Its sigmoid is shown only for comparison. Brier score and ECE are reported for both the raw sigmoid and the calibrated probability on the Performance page.
          </div>
          <div>
            <div className="font-medium text-slate-100">2. Calibration</div>
            Platt scaling fits <span className="font-mono">p = σ(a·z + b)</span> by logistic regression; isotonic regression fits a monotone step function.
            Both are fitted on the calibration split only; the one with lower Brier score on the development split is kept.
          </div>
          <div>
            <div className="font-medium text-slate-100">3. Bayes: prior, likelihood, posterior</div>
            <Code>{`LR              = odds(p_cal) / odds(calibration prior)      likelihood ratio of the score
posterior odds = prior odds × LR
posterior      = odds / (1 + odds)`}</Code>
            <div className="mt-2">Worked example: p = 0.90 on a 50/50 calibration set gives LR = 9. If only 10% of images in your setting are AI (prior odds 1/9),
              the posterior is exactly 50%. A strong score means little when AI images are rare. The step assumes P(score | class) is the same in your setting;
              the distribution-shift table checks how well that holds.</div>
          </div>
          <div>
            <div className="font-medium text-slate-100">4. Uncertainty</div>
            The calibrator is refitted on 200 bootstrap resamples of the calibration set; the 5th–95th percentile gives a 90% interval, transformed through the same Bayes step.
            It captures calibration uncertainty only, not model error on unfamiliar generators.
          </div>
          <div>
            <div className="font-medium text-slate-100">5. Abstention with explicit costs</div>
            Calling AI costs (1 − posterior) × C, calling real costs posterior × C, abstaining costs A. Minimising expected cost gives thresholds at
            <span className="font-mono"> A/C </span> and <span className="font-mono">1 − A/C</span> (20% / 80% with C = 10, A = 2). VERITY decides only if the <i>whole interval</i> clears a threshold.
            It also abstains when a JPEG q75 copy or a 75% resize moves the calibrated probability by more than the 95th-percentile change seen on development images, and when an image is under 256 px.
          </div>
          <div>
            <div className="font-medium text-slate-100">6. No double counting</div>
            EXIF, generator text fields, and C2PA markers are displayed as context but never multiplied into the posterior: they have no validated likelihood, and they are correlated with the pixels
            (a platform that strips EXIF also recompresses). The stability check only gates abstention. It does not add evidence either.
          </div>
        </div>
      </Card>

      <Card>
        <Title icon={<FlaskConical size={16} />}>Evaluation</Title>
        <p className="text-sm leading-relaxed text-slate-400">
          AUROC (ranking quality, with a 95% bootstrap interval), Brier score and Expected Calibration Error (10 equal-width bins), plus precision, recall, F1 and false-positive rate at a 0.5 threshold.
          Test A and B are touched only after every choice is frozen. With a few hundred images per test split the intervals are wide: differences of a point or two are noise.
        </p>
      </Card>

      <Card>
        <Title icon={<AlertOctagon size={16} />}>Limitations</Title>
        <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-400">
          <li>A new generator released after the detector was built can fool it; calibration measured on older generators will then be too optimistic.</li>
          <li>Heavy compression, screenshots, cropping, filters and partial AI edits (inpainting) are weakly covered. Only mild JPEG and resize perturbations are tested.</li>
          <li>The model looks at a centre crop (384 px after resizing), so an edit near the edges can be missed.</li>
          <li>Reddit labels come from the subreddit, so a small share of labels may be wrong.</li>
          <li>The prior is your judgement; a wrong prior gives a wrong posterior, however well calibrated the score is.</li>
          <li>Images of people, news events and stock photography dominate the data; other content (medical, satellite, artwork) is untested.</li>
          <li>A "real" verdict is never a certificate of authenticity, and an "AI" verdict is never evidence of intent to deceive.</li>
        </ul>
        <div className="mt-4"><Callout tone="cyan">Use VERITY to triage suspicious images, then check provenance (source, reverse image search, Content Credentials) before drawing conclusions.</Callout></div>
      </Card>
    </div>
  );
}
