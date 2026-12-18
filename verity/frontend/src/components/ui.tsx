import type { ReactNode } from "react";

export const Card = ({ children, className = "" }: { children: ReactNode; className?: string }) => (
  <section className={`rounded-2xl border border-navy-600/60 bg-navy-900/80 p-5 shadow-[0_1px_0_rgba(255,255,255,0.03)_inset] ${className}`}>
    {children}
  </section>
);

export const Title = ({ icon, children, hint }: { icon?: ReactNode; children: ReactNode; hint?: string }) => (
  <div className="mb-4 flex items-start justify-between gap-3">
    <h3 className="flex items-center gap-2 text-base font-semibold text-slate-100">
      {icon && <span className="text-cyan-400">{icon}</span>}
      {children}
    </h3>
    {hint && <span className="max-w-[55%] text-right text-xs text-slate-500">{hint}</span>}
  </div>
);

export const Stat = ({ label, value, sub, accent }: { label: string; value: ReactNode; sub?: ReactNode; accent?: boolean }) => (
  <div className="rounded-xl border border-navy-600/50 bg-navy-800/60 p-4">
    <div className="text-sm text-slate-400">{label}</div>
    <div className={`mt-1 text-2xl font-semibold tabular-nums ${accent ? "text-cyan-300" : "text-slate-100"}`}>{value}</div>
    {sub && <div className="mt-1 text-xs text-slate-500">{sub}</div>}
  </div>
);

export const Pill = ({ children, tone = "slate" }: { children: ReactNode; tone?: "slate" | "cyan" | "amber" | "rose" | "emerald" }) => {
  const tones = {
    slate: "border-slate-600/50 text-slate-300 bg-slate-500/10",
    cyan: "border-cyan-400/40 text-cyan-300 bg-cyan-400/10",
    amber: "border-amber-400/40 text-amber-300 bg-amber-400/10",
    rose: "border-rose-400/40 text-rose-300 bg-rose-400/10",
    emerald: "border-emerald-400/40 text-emerald-300 bg-emerald-400/10",
  };
  return <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs ${tones[tone]}`}>{children}</span>;
};

export const Callout = ({ tone = "amber", children }: { tone?: "amber" | "rose" | "cyan"; children: ReactNode }) => {
  const t = {
    amber: "border-amber-400/30 bg-amber-400/5 text-amber-200",
    rose: "border-rose-400/40 bg-rose-500/10 text-rose-200",
    cyan: "border-cyan-400/30 bg-cyan-400/5 text-cyan-100",
  }[tone];
  return <div className={`rounded-xl border px-4 py-3 text-sm leading-relaxed ${t}`}>{children}</div>;
};

export const Code = ({ children }: { children: ReactNode }) => (
  <pre className="overflow-x-auto rounded-lg border border-navy-600/60 bg-navy-950 p-3 font-mono text-xs leading-relaxed text-cyan-200">{children}</pre>
);

export const chartTooltip = {
  contentStyle: { background: "#0a1226", border: "1px solid #223559", borderRadius: 8, fontSize: 12, color: "#e2e8f0" },
  labelStyle: { color: "#94a3b8" },
};