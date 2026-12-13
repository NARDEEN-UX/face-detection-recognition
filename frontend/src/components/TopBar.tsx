import { Moon, RefreshCw, Sun, Wifi, WifiOff } from "lucide-react";
import type { AppView } from "./Sidebar";
import type { DatasetSummary, HealthResponse } from "../types/phase1";

const viewDetails: Record<AppView, { eyebrow: string; title: string }> = {
  overview: { eyebrow: "Workspace · Overview", title: "Face recognition intelligence" },
  phase1: { eyebrow: "Research workbench · Phase 01", title: "Face detection studio" },
  phase2: { eyebrow: "Research workbench · Phase 02", title: "Preprocessing & split studio" },
  phase3: { eyebrow: "Research workbench · Phase 03", title: "PCA / Eigenfaces studio" },
  phase4: { eyebrow: "Research workbench · Phase 04", title: "Euclidean recognition studio" },
  phase5: { eyebrow: "Research workbench · Phase 05", title: "Classifier training studio" },
  phase6: { eyebrow: "Research workbench · Phase 06", title: "Evaluation & ROC studio" },
};

export function TopBar({
  view,
  health,
  summary,
  latency,
  dark,
  onToggleTheme,
  onRetry,
}: {
  view: AppView;
  health: HealthResponse | null;
  summary: DatasetSummary | null;
  latency: number | null;
  dark: boolean;
  onToggleTheme: () => void;
  onRetry: () => void;
}) {
  const connected = health?.status === "ok" && health.dataset_accessible;
  const { eyebrow, title } = viewDetails[view];
  return (
    <>
      <header className="sticky top-0 z-20 flex min-h-[76px] items-center justify-between border-b border-slate-200/80 bg-white/80 px-5 backdrop-blur-xl dark:border-slate-800 dark:bg-slate-950/80 md:px-8">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.24em] text-cyan-600 dark:text-cyan-300">{eyebrow}</p>
          <h1 className="mt-1 text-lg font-bold tracking-tight text-slate-950 dark:text-white">{title}</h1>
        </div>
        <div className="flex items-center gap-3">
          <div className={`hidden items-center gap-2 rounded-full border px-3 py-2 text-[11px] font-semibold sm:flex ${connected ? "border-lime-200 bg-lime-50 text-lime-700 dark:border-lime-400/20 dark:bg-lime-400/10 dark:text-lime-300" : "border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-400/20 dark:bg-amber-400/10 dark:text-amber-300"}`}>
            {connected ? <Wifi size={14} /> : <WifiOff size={14} />}
            <span>{connected ? "Connected to FastAPI (uvicorn)" : "Backend offline"}</span>
            {latency !== null ? <span className="font-mono opacity-70">{latency}ms</span> : null}
          </div>
          <div className="hidden rounded-full border border-slate-200 bg-white px-3 py-2 text-[11px] font-semibold text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400 md:block">
            {summary?.total_images ?? "—"} dataset images
          </div>
          <button onClick={onToggleTheme} className="flex h-9 items-center gap-2 rounded-xl border border-slate-200 px-2.5 text-slate-500 transition hover:border-cyan-300 hover:text-cyan-600 dark:border-slate-800 dark:text-slate-400" aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} title={dark ? "Switch to light mode" : "Switch to dark mode"} aria-pressed={dark}>
            {dark ? <Sun size={17} /> : <Moon size={17} />}<span className="hidden text-[10px] font-bold sm:inline">{dark ? "Light" : "Dark"}</span>
          </button>
        </div>
      </header>
      {!connected ? (
        <div className="flex items-center justify-between gap-4 border-b border-amber-200 bg-amber-50 px-5 py-3 text-xs text-amber-800 dark:border-amber-400/20 dark:bg-amber-400/5 dark:text-amber-200 md:px-8">
          <span><strong>FastAPI is not reachable.</strong> Start it with <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono dark:bg-amber-400/10">python -m uvicorn app.main:app --reload --app-dir backend</code></span>
          <button onClick={onRetry} className="flex shrink-0 items-center gap-1.5 rounded-lg border border-amber-300 px-2.5 py-1.5 font-semibold transition hover:bg-amber-100 dark:border-amber-400/30 dark:hover:bg-amber-400/10"><RefreshCw size={13} /> Retry</button>
        </div>
      ) : null}
    </>
  );
}
