import { useEffect, useState } from "react";
import { Activity, BookOpen, ScanSearch, ShieldAlert } from "lucide-react";
import { getHealth } from "./lib/api";
import type { Health } from "./types";
import Analyze from "./pages/Analyze";
import Performance from "./pages/Performance";
import Methodology from "./pages/Methodology";
import { Pill } from "./components/ui";

type Page = "analyze" | "performance" | "methodology";
const NAV: { id: Page; label: string; icon: JSX.Element }[] = [
  { id: "analyze", label: "Analyze", icon: <ScanSearch size={16} /> },
  { id: "performance", label: "Performance", icon: <Activity size={16} /> },
  { id: "methodology", label: "Methodology", icon: <BookOpen size={16} /> },
];

const fromHash = (): Page => {
  const h = window.location.hash.replace("#", "");
  return h === "performance" || h === "methodology" ? h : "analyze";
};

export default function App() {
  const [page, setPage] = useState<Page>(fromHash());
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);

  useEffect(() => {
    const on = () => setPage(fromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  useEffect(() => {
    getHealth().then((h) => { setHealth(h); setDown(false); }).catch(() => setDown(true));
  }, [page]);

  const go = (p: Page) => { window.location.hash = p; setPage(p); };

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-navy-600/50 bg-navy-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden>
              <rect width="32" height="32" rx="8" fill="#0f1b36" stroke="#223559" />
              <path d="M8 9l8 15 8-15" fill="none" stroke="#22d3ee" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <div>
              <div className="text-lg font-semibold tracking-[0.25em] text-slate-100">VERITY</div>
              <div className="-mt-1 text-[11px] text-slate-500">AI image authenticity checker</div>
            </div>
          </div>
          <nav className="flex gap-1">
            {NAV.map((n) => (
              <button key={n.id} onClick={() => go(n.id)}
                className={`flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm transition ${
                  page === n.id ? "bg-cyan-400/10 text-cyan-300 ring-1 ring-cyan-400/30" : "text-slate-400 hover:bg-navy-800 hover:text-slate-200"}`}>
                {n.icon}<span className="hidden sm:inline">{n.label}</span>
              </button>
            ))}
          </nav>
          <div className="hidden items-center gap-2 md:flex">
            {down ? <Pill tone="rose">Server offline</Pill> : health && (
              <>
                <Pill tone={health.model_ready ? "emerald" : "amber"}>{health.model_ready ? "Detector ready" : "Detector not loaded"}</Pill>
                <Pill tone={health.calibrated ? "cyan" : "amber"}>{health.calibrated ? "Calibrated" : "Not calibrated"}</Pill>
              </>
            )}
          </div>
        </div>
        {health?.dev_stub && (
          <div className="border-t border-rose-400/40 bg-rose-500/15 px-5 py-1.5 text-center text-xs text-rose-200">
            <ShieldAlert size={13} className="mr-1 inline" /> DEV STUB MODE: results come from a placeholder, not a forensic model. Never use for the demo or report.
          </div>
        )}
      </header>

      <main className="mx-auto max-w-7xl px-5 py-8">
        {down && (
          <div className="mb-6 rounded-xl border border-rose-400/40 bg-rose-500/10 p-4 text-sm text-rose-200">
            Cannot reach the VERITY server. Start it with <code className="font-mono">uvicorn app.main:app --port 8000</code> in the backend folder.
          </div>
        )}
        {health && !health.model_ready && !down && (
          <div className="mb-6 rounded-xl border border-amber-400/40 bg-amber-400/10 p-4 text-sm text-amber-200">
            The detector failed to load: <span className="font-mono">{health.model_error ?? "still loading"}</span>
          </div>
        )}
        {page === "analyze" && <Analyze health={health} />}
        {page === "performance" && <Performance />}
        {page === "methodology" && <Methodology />}
      </main>

      <footer className="border-t border-navy-600/40 px-5 py-6 text-center text-xs text-slate-600">
        VERITY estimates probabilities; it does not prove authenticity. Images are processed in memory and never stored.
      </footer>
    </div>
  );
}