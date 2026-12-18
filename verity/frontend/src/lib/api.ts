import type { AnalyzeResult, Health, Metrics } from "../types";

async function fail(r: Response): Promise<never> {
  let msg = `${r.status} ${r.statusText}`;
  try { const j = await r.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
  throw new Error(msg);
}

export async function getHealth(): Promise<Health> {
  const r = await fetch("/api/health");
  if (!r.ok) return fail(r);
  return r.json();
}

export async function getMetrics(): Promise<Metrics | null> {
  const r = await fetch("/api/metrics");
  if (r.status === 404) return null;
  if (!r.ok) return fail(r);
  return r.json();
}

export async function analyze(file: File, prior: number, stability: boolean): Promise<AnalyzeResult> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("prior", String(prior));
  fd.append("stability", String(stability));
  const r = await fetch("/api/analyze", { method: "POST", body: fd });
  if (!r.ok) return fail(r);
  return r.json();
}
