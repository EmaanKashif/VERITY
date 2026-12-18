import { useEffect, useState } from "react";
import { Area, AreaChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, BarChart3, Loader2, Target } from "lucide-react";
import { getMetrics } from "../lib/api";
import { num, pct } from "../lib/prob";
import type { Metrics } from "../types";
import { Callout, Card, chartTooltip, Code, Pill, Stat, Title } from "../components/ui";

const SPLIT_LABEL: Record<string, string> = {
  testA: "Test A · unseen generators", testB: "Test B · in the wild (Reddit)", dev: "Development (for method choice)",
};
const C = { cal: "#22d3ee", raw: "#f59e0b", ideal: "#475569", real: "#34d399", fake: "#fb7185" };

export default function Performance() {
  const [m, setM] = useState<Metrics | null | undefined>(undefined);
  const [err, setErr] = useState<string | null>(null);
  const [split, setSplit] = useState("testA");

  useEffect(() => { getMetrics().then(setM).catch((e) => { setErr(String(e)); setM(null); }); }, []);

  if (m === undefined) return <div className="flex justify-center p-20 text-slate-500"><Loader2 className="animate-spin" /></div>;
  if (!m) {
    return (
      <Card className="mx-auto max-w-2xl">
        <Title icon={<Activity size={16} />}>No evaluation results yet</Title>
        <p className="mb-3 text-sm text-slate-400">
          {err ?? "This page shows measured results only, so it stays empty until you run the pipeline on your machine."}
        </p>
        <Code>{`cd backend
python -m ml.sample      # stream ~3,000 OpenFake images
python -m ml.score       # run the detector
python -m ml.calibrate   # fit calibration, write artifacts/metrics.json`}</Code>
      </Card>
    );
  }

  const s = m.splits[split];
  const op = m.operating_point[split];
  const rel = m.reliability[split];
  const total = Object.values(m.meta.n).reduce((a, b) => a + b.real + b.fake, 0);
  const hist = m.hist.bins.map((b, i) => ({ z: Number(b.toFixed(1)), real: m.hist.splits[split].real[i], fake: m.hist.splits[split].fake[i] }));
  const relData = (k: "raw" | "calibrated") => rel[k].map((b) => ({ x: b.conf, y: b.acc, n: b.n }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">Measured performance</h2>
          <p className="text-sm text-slate-500">
            {total.toLocaleString()} images from {m.meta.dataset.repo} ({m.meta.dataset.revision}) · calibration: {m.meta.method} · generated {new Date(m.meta.created).toLocaleString()}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {["testA", "testB", "dev"].filter((k) => m.splits[k]).map((k) => (
            <button key={k} onClick={() => setSplit(k)}
              className={`rounded-lg border px-3 py-1.5 text-xs transition ${split === k ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-200" : "border-navy-600 text-slate-400 hover:text-slate-200"}`}>
              {SPLIT_LABEL[k] ?? k}
            </button>
          ))}
        </div>
      </div>

      {split === "dev" && <Callout tone="amber">Development data was used to choose the calibration method and the stability limit, so these numbers are optimistic. Quote Test A and Test B.</Callout>}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="AUROC" accent value={num(s.calibrated.auroc)} sub={`95% CI ${num(s.calibrated.auroc_ci[0])}–${num(s.calibrated.auroc_ci[1])}`} />
        <Stat label="Brier score" value={<>{num(s.raw.brier)} → <span className="text-cyan-300">{num(s.calibrated.brier)}</span></>} sub="raw sigmoid → calibrated (lower is better)" />
        <Stat label="ECE" value={<>{num(s.raw.ece)} → <span className="text-cyan-300">{num(s.calibrated.ece)}</span></>} sub="raw sigmoid → calibrated (10 bins)" />
        <Stat label="Images" value={`${s.n.real + s.n.fake}`} sub={`${s.n.real} real · ${s.n.fake} AI`} />
        <Stat label="Precision" value={pct(s.calibrated.precision, 1)} sub="AI called, threshold 0.5" />
        <Stat label="Recall" value={pct(s.calibrated.recall, 1)} sub="AI images caught" />
        <Stat label="F1" value={num(s.calibrated.f1)} />
        <Stat label="False-positive rate" value={pct(s.calibrated.fpr, 1)} sub="real photos wrongly called AI" />
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card>
          <Title icon={<Target size={16} />} hint="Points on the diagonal = honest probabilities">Reliability diagram</Title>
          <div className="h-72">
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                <CartesianGrid />
                <XAxis type="number" dataKey="x" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} label={{ value: "Predicted probability", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11 }} />
                <YAxis type="number" dataKey="y" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} label={{ value: "Observed AI share", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={C.ideal} strokeDasharray="5 5" />
                <Tooltip {...chartTooltip} formatter={(v: number) => pct(v, 1)} />
                <Legend verticalAlign="top" height={28} />
                <Scatter name="Raw sigmoid" data={relData("raw")} fill={C.raw} line={{ stroke: C.raw }} />
                <Scatter name="Calibrated" data={relData("calibrated")} fill={C.cal} line={{ stroke: C.cal }} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <Title icon={<BarChart3 size={16} />} hint="Distinct score shapes = separable">Raw score distributions</Title>
          <div className="h-72">
            <ResponsiveContainer>
              <AreaChart data={hist} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                <CartesianGrid />
                <XAxis dataKey="z" label={{ value: "Raw logit", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                <Tooltip {...chartTooltip} formatter={(v: number) => pct(v, 1)} />
                <Legend verticalAlign="top" height={28} />
                <Area type="monotone" dataKey="real" name="Real" stroke={C.real} fill={C.real} fillOpacity={0.25} />
                <Area type="monotone" dataKey="fake" name="AI-generated" stroke={C.fake} fill={C.fake} fillOpacity={0.25} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <Title hint="Calibrated probabilities">ROC curve</Title>
          <div className="h-72">
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                <CartesianGrid />
                <XAxis type="number" dataKey="fpr" domain={[0, 1]} label={{ value: "False-positive rate", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11 }} />
                <YAxis type="number" dataKey="tpr" domain={[0, 1]} label={{ value: "True-positive rate", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={C.ideal} strokeDasharray="5 5" />
                <Tooltip {...chartTooltip} formatter={(v: number) => v.toFixed(3)} />
                <Scatter name="ROC" data={m.roc[split]} fill={C.cal} line={{ stroke: C.cal, strokeWidth: 2 }} shape={() => <g />} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <Title hint="Abstaining on the least confident cases">Error vs coverage</Title>
          <div className="h-72">
            <ResponsiveContainer>
              <LineChart data={m.selective[split]} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                <CartesianGrid />
                <XAxis dataKey="coverage" tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} label={{ value: "Share of images answered", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} label={{ value: "Error rate", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }} />
                <Tooltip {...chartTooltip} formatter={(v: number) => pct(v, 1)} labelFormatter={(v) => `coverage ${pct(Number(v), 0)}`} />
                <Line type="monotone" dataKey="error" name="Error" stroke={C.cal} strokeWidth={2} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {op && (
        <Card>
          <Title hint="Same decision code as the live API, 50% prior, balanced strictness">Operating point with abstention</Title>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <Stat label="Abstained" accent value={pct(op.abstain_rate, 1)} />
            <Stat label="Accuracy if forced" value={pct(op.accuracy_if_forced, 1)} sub="answering every image" />
            <Stat label="Accuracy on answered" value={pct(op.accuracy_on_decided, 1)} sub={`${op.n_decided} images`} />
            <Stat label="FPR on answered" value={pct(op.fpr_on_decided, 1)} />
            <Stat label="Miss rate on answered" value={pct(op.fnr_on_decided, 1)} />
          </div>
        </Card>
      )}

      <div className="grid gap-5 xl:grid-cols-2">
        <Card>
          <Title hint="Detection rate per generator, false alarms per real source">Where it works and where it fails</Title>
          <div className="max-h-96 space-y-1.5 overflow-y-auto pr-1">
            {(m.per_source[split] ?? []).map((r) => (
              <div key={r.label + r.name} className="grid grid-cols-[1fr_auto] items-center gap-3 text-xs">
                <div>
                  <div className="flex items-center justify-between text-slate-300">
                    <span className="truncate">{r.name} <span className="text-slate-600">· n={r.n}</span></span>
                    <Pill tone={r.label === "fake" ? "rose" : "emerald"}>{r.label === "fake" ? "AI caught" : "false alarms"}</Pill>
                  </div>
                  <div className="mt-1 h-1.5 rounded bg-navy-800"><div className="h-1.5 rounded" style={{ width: pct(r.rate_called_ai), background: r.label === "fake" ? C.fake : C.real }} /></div>
                </div>
                <span className="w-12 text-right font-mono text-slate-200">{pct(r.rate_called_ai)}</span>
              </div>
            ))}
          </div>
        </Card>

        <Card>
          <Title hint="Does P(score | class) transfer? Large shifts weaken the Bayes step">Distribution-shift check</Title>
          <table className="w-full text-xs">
            <thead><tr className="text-left text-slate-500"><th className="pb-2">Class · split</th><th className="pb-2 text-right">KS</th><th className="pb-2 text-right">Mean logit: calib → split</th></tr></thead>
            <tbody>
              {(["real", "fake"] as const).flatMap((lab) => Object.entries(m.shift[lab] ?? {}).map(([sp, v]) => (
                <tr key={lab + sp} className="border-t border-navy-700">
                  <td className="py-1.5 text-slate-300">{lab === "real" ? "Real" : "AI"} · {sp === "testA" ? "Test A" : "Test B"}</td>
                  <td className={`py-1.5 text-right font-mono ${v.ks > 0.3 ? "text-amber-300" : "text-slate-200"}`}>{num(v.ks, 2)}</td>
                  <td className="py-1.5 text-right font-mono text-slate-200">{num(v.mean_calibration, 2)} → {num(v.mean_split, 2)}</td>
                </tr>
              )))}
            </tbody>
          </table>
          <p className="mt-3 text-xs leading-relaxed text-slate-500">
            KS is the largest gap between two score distributions (0 = identical, 1 = disjoint). Where it is large, calibrated
            probabilities should be read as optimistic or pessimistic for that kind of image, as the reliability diagram for that split shows.
          </p>

          {m.robustness && (
            <div className="mt-5 border-t border-navy-700 pt-4">
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">Robustness (dev, n={m.robustness.n})</div>
              <div className="grid grid-cols-3 gap-2 text-center text-xs">
                <Stat label="AUROC original" value={num(m.robustness.auroc.original)} />
                <Stat label="AUROC JPEG 75" value={num(m.robustness.auroc.jpeg75)} />
                <Stat label="AUROC resize 75%" value={num(m.robustness.auroc.resize075)} />
              </div>
              <p className="mt-2 text-xs text-slate-500">
                Stability limit {pct(m.robustness.tau, 1)} flags {pct(m.robustness.flagged_fraction, 0)} of dev images;
                error among flagged {pct(m.robustness.error_if_flagged, 1)} vs {pct(m.robustness.error_if_not_flagged, 1)} otherwise.
              </p>
            </div>
          )}
        </Card>
      </div>

      <Card>
        <Title>Calibration method selection (development set)</Title>
        <div className="grid gap-3 sm:grid-cols-2">
          {Object.entries(m.meta.method_selection).map(([k, v]) => (
            <Stat key={k} label={`${k}${k === m.meta.method ? " · selected" : ""}`} accent={k === m.meta.method} value={`Brier ${num(v.brier, 4)}`} sub={`ECE ${num(v.ece, 4)}`} />
          ))}
        </div>
      </Card>
    </div>
  );
}
