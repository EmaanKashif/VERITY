import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  CheckCircle2, ChevronDown, FileSearch, HelpCircle, Info, Loader2, RotateCcw, ScanSearch,
  ShieldAlert, Sigma, UploadCloud, Waves,
} from "lucide-react";
import { analyze } from "../lib/api";
import { derive, pct, num, type Derived } from "../lib/prob";
import type { AnalyzeResult, Health, Verdict } from "../types";
import { Callout, Card, Code, Pill } from "../components/ui";

const VERDICT: Record<Verdict, { label: string; sub: string; ring: string; text: string; icon: JSX.Element }> = {
  ai: {
    label: "Likely AI-generated", sub: "The evidence points to this image being made by an AI tool.",
    ring: "border-rose-400/40 bg-rose-400/10", text: "text-rose-300", icon: <ShieldAlert size={26} />,
  },
  real: {
    label: "Likely a real photograph", sub: "The evidence points to this being a real photo.",
    ring: "border-emerald-400/40 bg-emerald-400/10", text: "text-emerald-300", icon: <CheckCircle2 size={26} />,
  },
  inconclusive: {
    label: "Can't tell for sure", sub: "The evidence is not strong enough either way, so VERITY will not guess.",
    ring: "border-amber-400/40 bg-amber-400/10", text: "text-amber-300", icon: <HelpCircle size={26} />,
  },
  uncalibrated: {
    label: "Raw score only", sub: "No calibrator is installed, so there is no probability yet.",
    ring: "border-slate-500/40 bg-slate-500/10", text: "text-slate-300", icon: <HelpCircle size={26} />,
  },
};

const STRICTNESS = [
  { id: 3, label: "Answer more often", note: "calls at 70% / 30%" },
  { id: 2, label: "Balanced", note: "calls at 80% / 20%" },
  { id: 1, label: "Be very sure", note: "calls at 90% / 10%" },
];
const PRIORS = [
  { label: "No idea", v: 0.5 },
  { label: "Mostly real photos", v: 0.1 },
  { label: "Mostly AI art", v: 0.9 },
];

function Gauge({ d }: { d: Derived }) {
  const w = (x: number) => `${Math.min(Math.max(x, 0), 1) * 100}%`;
  return (
    <div>
      <div className="relative h-3 rounded-full bg-navy-800">
        <div className="absolute inset-y-0 left-0 rounded-l-full bg-emerald-400/25" style={{ width: w(d.tReal) }} />
        <div className="absolute inset-y-0 bg-amber-300/15" style={{ left: w(d.tReal), width: w(d.tAi - d.tReal) }} />
        <div className="absolute inset-y-0 right-0 rounded-r-full bg-rose-400/25" style={{ width: w(1 - d.tAi) }} />
        <div className="absolute inset-y-0 rounded-full bg-cyan-300/40" style={{ left: w(d.lo), width: w(Math.max(d.hi - d.lo, 0.006)) }} />
        <div className="absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-navy-950 bg-cyan-300 shadow-[0_0_12px_rgba(34,211,238,0.8)]"
          style={{ left: w(d.posterior) }} />
      </div>
      <div className="relative mt-2 h-4 text-xs text-slate-400">
        <span className="absolute left-0" style={{ width: w(d.tReal) }}>Likely real</span>
        <span className="absolute text-center" style={{ left: w(d.tReal), width: w(d.tAi - d.tReal) }}>Not sure</span>
        <span className="absolute right-0 text-right" style={{ width: w(1 - d.tAi) }}>Likely AI</span>
      </div>
    </div>
  );
}

function reasonText(code: string, d: Derived, r: AnalyzeResult): string {
  if (code === "evidence_not_decisive")
    return `The estimate could reasonably be anywhere from ${pct(d.lo)} to ${pct(d.hi)}. That range is not clearly on one side, so VERITY does not make a call.`;
  if (code === "unstable_under_recompression")
    return `The score changed a lot when the image was lightly compressed or resized (by up to ${pct(r.stability?.max_abs_delta, 0)} points). That makes it unreliable for this image.`;
  if (code === "image_too_small") return "The image is too small (under 256 pixels on its short side) to judge reliably.";
  return code;
}

function Disclosure({ title, icon, children }: { title: string; icon: ReactNode; children: ReactNode }) {
  return (
    <details className="group rounded-2xl border border-navy-600/60 bg-navy-900/80">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-5 py-4 text-sm font-medium text-slate-200 [&::-webkit-details-marker]:hidden">
        <span className="flex items-center gap-2"><span className="text-cyan-400">{icon}</span>{title}</span>
        <ChevronDown size={18} className="text-slate-500 transition group-open:rotate-180" />
      </summary>
      <div className="border-t border-navy-700 px-5 py-5">{children}</div>
    </details>
  );
}

export default function Analyze({ health }: { health: Health | null }) {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [res, setRes] = useState<AnalyzeResult | null>(null);
  const [prior, setPrior] = useState(0.5);
  const [cAbs, setCAbs] = useState(2);
  const [stab, setStab] = useState(true);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  const pick = (f: File | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) { setErr("Please choose an image file (JPEG, PNG or WebP)."); return; }
    setErr(null); setRes(null); setFile(f);
    setUrl((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(f); });
  };

  const run = async () => {
    if (!file) return;
    setBusy(true); setErr(null);
    try { setRes(await analyze(file, prior, stab)); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); setRes(null); }
    finally { setBusy(false); }
  };

  const d = useMemo(() => (res ? derive(res, prior, cAbs) : null), [res, prior, cAbs]);
  const v = res ? VERDICT[d?.verdict ?? "uncalibrated"] : null;
  const customPrior = Math.abs(prior - 0.5) > 0.005;
  const notReady = health ? !health.model_ready : false;

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[400px_1fr]">
      {/* ---------------- left: upload ---------------- */}
      <div className="space-y-4 lg:sticky lg:top-24">
        <Card>
          <h2 className="text-lg font-semibold text-slate-100">Check an image</h2>
          <p className="mb-4 mt-1 text-sm text-slate-400">Upload a photo and VERITY estimates how likely it is to be AI-generated.</p>
          <div
            onClick={() => input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); }}
            className={`flex min-h-60 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed text-center transition ${
              drag ? "border-cyan-400 bg-cyan-400/10" : "border-navy-600 hover:border-cyan-400/50 hover:bg-navy-800/50"}`}
          >
            {url ? (
              <img src={url} alt="Uploaded preview" className="max-h-80 w-full object-contain" />
            ) : (
              <div className="p-6 text-slate-400">
                <UploadCloud size={30} className="mx-auto mb-2 text-cyan-400" />
                <div className="text-sm text-slate-200">Drop an image here, or click to choose one</div>
                <div className="mt-1 text-xs text-slate-500">JPEG, PNG or WebP, up to 15 MB</div>
              </div>
            )}
          </div>
          <input ref={input} type="file" accept="image/*" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
          {file && <div className="mt-2 flex items-center justify-between gap-2 text-xs text-slate-500">
            <span className="truncate">{file.name}</span>
            <button onClick={() => input.current?.click()} className="shrink-0 text-cyan-400 hover:text-cyan-300">Change</button>
          </div>}

          <button onClick={run} disabled={!file || busy || notReady}
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 py-3.5 text-base font-semibold text-navy-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40">
            {busy ? <Loader2 size={18} className="animate-spin" /> : <ScanSearch size={18} />}
            {busy ? "Analyzing…" : "Analyze image"}
          </button>
          {!file && <p className="mt-2 text-center text-xs text-slate-500">Choose an image to enable the button.</p>}
          {busy && stab && <p className="mt-2 text-center text-xs text-slate-500">This takes a few seconds.</p>}
          {err && <div className="mt-3"><Callout tone="rose">{err}</Callout></div>}
        </Card>

        <details className="group rounded-2xl border border-navy-600/60 bg-navy-900/80">
          <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-sm text-slate-300 [&::-webkit-details-marker]:hidden">
            <span className="flex items-center gap-2"><Sigma size={16} className="text-cyan-400" />Advanced options
              {customPrior && <Pill tone="amber">custom assumption</Pill>}</span>
            <ChevronDown size={18} className="text-slate-500 transition group-open:rotate-180" />
          </summary>
          <div className="space-y-5 border-t border-navy-700 px-5 py-5">
            <div>
              <div className="text-sm font-medium text-slate-200">Do you know where this image came from?</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                Only change this if you really know how common AI images are in the place this one came from. If you don't, leave it on <b>No idea</b>.
              </p>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {PRIORS.map((p) => (
                  <button key={p.label} onClick={() => setPrior(p.v)}
                    className={`rounded-full border px-3 py-1 text-xs transition ${Math.abs(prior - p.v) < 0.005 ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-200" : "border-navy-600 text-slate-400 hover:text-slate-200"}`}>
                    {p.label}
                  </button>
                ))}
              </div>
              <div className="mt-3 flex items-center gap-3">
                <input type="range" min={1} max={99} value={Math.round(prior * 100)} onChange={(e) => setPrior(Number(e.target.value) / 100)} className="w-full" />
                <span className="w-12 text-right text-sm tabular-nums text-cyan-300">{pct(prior)}</span>
              </div>
              <div className="text-xs text-slate-500">Share of images from this source that are AI-generated.</div>
            </div>
            <div>
              <div className="text-sm font-medium text-slate-200">How sure should VERITY be before it answers?</div>
              <div className="mt-2 grid grid-cols-3 gap-1.5">
                {STRICTNESS.map((s) => (
                  <button key={s.id} onClick={() => setCAbs(s.id)}
                    className={`rounded-lg border px-2 py-2 text-xs transition ${cAbs === s.id ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-200" : "border-navy-600 text-slate-400 hover:text-slate-200"}`}>
                    <div className="font-medium">{s.label}</div>
                    <div className="text-[10px] opacity-70">{s.note}</div>
                  </button>
                ))}
              </div>
            </div>
            <label className="flex cursor-pointer items-start gap-2 text-xs text-slate-400">
              <input type="checkbox" checked={stab} onChange={(e) => setStab(e.target.checked)} className="mt-0.5 accent-cyan-400" />
              <span>Extra check: also test a compressed and a resized copy of the image (takes about 3 times longer, makes answers more careful).</span>
            </label>
          </div>
        </details>
      </div>

      {/* ---------------- right: results ---------------- */}
      <div className="space-y-4">
        {!res && !busy && (
          <Card className="min-h-[420px]">
            <div className="mx-auto max-w-lg py-10 text-center">
              <ScanSearch size={36} className="mx-auto mb-3 text-cyan-400" />
              <div className="text-xl font-semibold text-slate-100">Is this image real?</div>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">
                VERITY gives you a probability, not a yes or no. When the evidence is weak it says so instead of guessing.
              </p>
              <ol className="mt-7 space-y-3 text-left text-sm">
                {["Upload an image on the left.", "Press Analyze image.", "Read the verdict, the probability and how sure we are."].map((t, i) => (
                  <li key={t} className="flex items-center gap-3 rounded-xl border border-navy-600/50 bg-navy-800/40 px-4 py-3 text-slate-300">
                    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-cyan-400/10 text-xs font-semibold text-cyan-300">{i + 1}</span>{t}
                  </li>
                ))}
              </ol>
            </div>
          </Card>
        )}
        {busy && (
          <Card className="flex min-h-[420px] flex-col items-center justify-center text-center">
            <Loader2 size={34} className="mb-3 animate-spin text-cyan-400" />
            <div className="text-lg text-slate-100">Analyzing your image…</div>
            <p className="mt-1 text-sm text-slate-500">Nothing is saved. The image is processed in memory.</p>
          </Card>
        )}

        {res && v && !busy && (
          <>
            {res.dev_stub && <Callout tone="rose">Dev stub mode: this number is not from a forensic model.</Callout>}
            <Card>
              <div className="flex items-start gap-4">
                <div className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl border ${v.ring} ${v.text}`}>{v.icon}</div>
                <div>
                  <div className={`text-2xl font-semibold ${v.text}`}>{v.label}</div>
                  <p className="mt-1 text-sm text-slate-400">
                    {d?.verdict === "inconclusive"
                      ? `Leans towards ${d.posterior < 0.5 ? "real" : "AI-generated"}, but not strongly enough to call it. VERITY would rather say so than guess.`
                      : v.sub}
                  </p>
                </div>
              </div>

              {d && res.calibrated ? (
                <>
                  <div className="mt-6 grid gap-4 sm:grid-cols-2">
                    <div className="rounded-xl border border-navy-600/50 bg-navy-800/50 p-4">
                      <div className="text-sm text-slate-400">Chance this image is AI-generated</div>
                      <div className="mt-1 text-5xl font-semibold tabular-nums text-slate-50">{pct(d.posterior, 0)}</div>
                    </div>
                    <div className="rounded-xl border border-navy-600/50 bg-navy-800/50 p-4">
                      <div className="text-sm text-slate-400">How sure are we?</div>
                      <div className="mt-1 text-2xl font-semibold tabular-nums text-slate-100">{pct(d.lo, 0)} to {pct(d.hi, 0)}</div>
                      <div className="mt-1 text-xs text-slate-500">Likely range (90% interval). A narrow range means more certainty.</div>
                    </div>
                  </div>
                  <div className="mt-6"><Gauge d={d} /></div>

                  <div className="mt-5 space-y-2">
                    {customPrior && (
                      <Callout tone="cyan">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span>This result uses your starting assumption that <b>{pct(prior)}</b> of images from this source are AI. It is not the detector alone.</span>
                          <button onClick={() => setPrior(0.5)} className="flex items-center gap-1 rounded-lg border border-cyan-400/40 px-2.5 py-1 text-xs text-cyan-200 hover:bg-cyan-400/10">
                            <RotateCcw size={12} />Reset to 50%
                          </button>
                        </div>
                      </Callout>
                    )}
                    {d.reasons.map((c) => <Callout key={c} tone="amber">{reasonText(c, d, res)}</Callout>)}
                    {d.verdict !== "inconclusive" && (
                      <p className="text-sm leading-relaxed text-slate-300">
                        Even the low end of the range is on the same side of the decision line, so VERITY makes a call.
                      </p>
                    )}
                  </div>
                </>
              ) : (
                <div className="mt-5">
                  <Callout tone="amber">
                    No calibrator found, so there is no probability yet. The raw detector score is {num(res.logit, 2)}, which is <b>not</b> a validated probability.
                    Run the evaluation pipeline to create <span className="font-mono">artifacts/calibrator.json</span>.
                  </Callout>
                </div>
              )}

              <div className="mt-5 flex items-start gap-2 rounded-xl bg-navy-800/40 px-4 py-3 text-xs leading-relaxed text-slate-400">
                <Info size={15} className="mt-0.5 shrink-0 text-slate-500" />
                <span>A probability is evidence, not proof. Results are less reliable for screenshots, copies saved from messaging apps or social media, and images from the newest AI tools.</span>
              </div>
            </Card>

            {d && (
              <Disclosure title="Show how this was calculated" icon={<Sigma size={17} />}>
                <ol className="space-y-4 text-sm">
                  <Step n={1} title="The detector gives a raw score">
                    The model outputs <b className="text-slate-100">z = {num(res.logit, 2)}</b>. Higher means more AI-like. On its own this is not a probability, because detectors are usually over-confident.
                  </Step>
                  <Step n={2} title={`Calibration turns the score into a probability (${res.method})`}>
                    A mapping fitted on labelled images the detector had never seen turns z into{" "}
                    <b className="text-slate-100">{pct(res.p_cal, 1)}</b> (range {pct(res.p_cal_ci?.[0], 1)} to {pct(res.p_cal_ci?.[1], 1)}).
                    Among calibration images that scored like this one, about this share were AI-generated.
                  </Step>
                  <Step n={3} title="Bayes' rule adds your starting assumption">
                    The calibration images were {pct(res.calib_prior)} AI. The score therefore carries a likelihood ratio of {num(d.lr, 2)}.
                    <div className="mt-2"><Code>{`posterior odds = prior odds × likelihood ratio
               = ${num(d.priorOdds, 3)} × ${num(d.lr, 2)} = ${num(d.postOdds, 3)}
probability    = ${pct(d.posterior, 1)}`}</Code></div>
                    <span className="text-xs text-slate-500">This only holds if the detector behaves on your image source as it did on the calibration data. The Performance page tests that.</span>
                  </Step>
                  <Step n={4} title="The decision allows for abstaining">
                    AI is called only if the low end of the range is at least {pct(d.tAi)}, and real only if the high end is at most {pct(d.tReal)}.
                    Otherwise VERITY says it cannot tell. The thresholds come from the costs: a wrong call costs 10, abstaining costs {cAbs}.
                  </Step>
                </ol>
              </Disclosure>
            )}

            <Disclosure title="Technical details (stability and metadata)" icon={<FileSearch size={17} />}>
              <div className="grid gap-6 xl:grid-cols-2">
                <div>
                  <div className="mb-2 flex items-center gap-2 text-sm font-medium text-slate-200"><Waves size={15} className="text-cyan-400" />Stability check</div>
                  {res.stability?.ran ? (
                    <>
                      {Object.keys(res.stability.deltas).length ? (
                        <table className="w-full text-sm">
                          <thead><tr className="text-left text-xs text-slate-500"><th className="pb-2 font-normal">Change made to image</th><th className="pb-2 text-right font-normal">Shift in probability</th></tr></thead>
                          <tbody>
                            {Object.entries(res.stability.deltas).map(([k, dv]) => (
                              <tr key={k} className="border-t border-navy-700"><td className="py-1.5 text-slate-300">{k === "jpeg75" ? "JPEG compression, quality 75" : "Resized to 75%"}</td>
                                <td className="py-1.5 text-right tabular-nums text-slate-100">{pct(dv, 1)}</td></tr>
                            ))}
                          </tbody>
                        </table>
                      ) : <p className="text-sm text-slate-400">Needs a calibrator to express changes in probability.</p>}
                      {res.stability.tau != null && (
                        <p className={`mt-3 text-xs ${res.stability.unstable ? "text-amber-300" : "text-slate-500"}`}>
                          Allowed shift: {pct(res.stability.tau, 1)}. {res.stability.unstable ? "Exceeded, so VERITY does not answer." : "Within the limit."}
                        </p>
                      )}
                    </>
                  ) : <p className="text-sm text-slate-500">Skipped. Turn on the extra check in Advanced options.</p>}
                  <p className="mt-4 text-xs text-slate-500">Detector: {res.detector.name} · {(res.timing_ms / 1000).toFixed(1)} s</p>
                </div>
                <div>
                  <div className="mb-2 flex items-center gap-2 text-sm font-medium text-slate-200"><FileSearch size={15} className="text-cyan-400" />Image metadata</div>
                  <dl className="grid grid-cols-[110px_1fr] gap-y-1.5 text-sm">
                    <Row k="Size" v={`${res.image.width} × ${res.image.height} (${res.image.megapixels} MP)`} />
                    <Row k="Format" v={`${res.image.format ?? "unknown"} · ${(res.image.size_bytes / 1024).toFixed(0)} KB`} />
                    <Row k="Camera" v={[res.metadata.exif.camera_make, res.metadata.exif.camera_model].filter(Boolean).join(" ") || "none found"} />
                    <Row k="Software" v={res.metadata.exif.software || "none found"} />
                    <Row k="Captured" v={res.metadata.exif.datetime_original || res.metadata.exif.datetime || "none found"} />
                    <Row k="GPS" v={res.metadata.gps_present ? "present (not displayed)" : "none"} />
                    <Row k="Generator fields" v={res.metadata.generation_fields.length ? res.metadata.generation_fields.join(", ") : "none"} />
                    <Row k="C2PA marker" v={res.metadata.c2pa_marker ? "bytes found (not verified)" : "none"} />
                  </dl>
                  <div className="mt-3 space-y-1.5">
                    {res.metadata.notes.map((n) => <p key={n} className="text-xs leading-relaxed text-slate-500">• {n}</p>)}
                    <p className="text-xs leading-relaxed text-slate-500">• Metadata is shown for context only. It is easy to remove or fake, so it is not used in the probability.</p>
                  </div>
                </div>
              </div>
            </Disclosure>
          </>
        )}
      </div>
    </div>
  );
}

const Step = ({ n, title, children }: { n: number; title: string; children: ReactNode }) => (
  <li className="flex gap-3">
    <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-cyan-400/40 bg-cyan-400/10 text-xs text-cyan-300">{n}</span>
    <div className="leading-relaxed text-slate-400"><div className="mb-0.5 font-medium text-slate-100">{title}</div>{children}</div>
  </li>
);
const Row = ({ k, v }: { k: string; v: string }) => (
  <><dt className="text-slate-500">{k}</dt><dd className="break-words text-slate-200">{v}</dd></>
);