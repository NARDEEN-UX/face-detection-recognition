import { Moon, RefreshCw, Sun } from "lucide-react";
import type { AppView } from "./Sidebar";
import type { DatasetSummary, HealthResponse } from "../types/phase1";

const viewDetails: Record<AppView, string> = {
  overview: "Overview",
  phase1: "Face detection",
  phase2: "Preprocessing & split",
  phase3: "PCA / Eigenfaces",
  phase4: "Recognition",
  phase5: "Training",
  phase6: "Evaluation",
};

const mobileItems: Array<{ id: AppView; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "phase1", label: "01 Detect" },
  { id: "phase2", label: "02 Preprocess" },
  { id: "phase3", label: "03 Eigenfaces" },
  { id: "phase4", label: "04 Recognize" },
  { id: "phase5", label: "05 Train" },
  { id: "phase6", label: "06 Evaluate" },
];

export function TopBar({
  view,
  health,
  summary,
  latency,
  dark,
  onToggleTheme,
  onRetry,
  onNavigate,
}: {
  view: AppView;
  health: HealthResponse | null;
  summary: DatasetSummary | null;
  latency: number | null;
  dark: boolean;
  onToggleTheme: () => void;
  onRetry: () => void;
  onNavigate: (view: AppView) => void;
}) {
  const connected = health?.status === "ok" && health.dataset_accessible;
  return (
    <>
      <header className="sticky top-0 z-20 flex min-h-[56px] items-center justify-between gap-4 border-b border-slate-200/80 bg-white/70 px-5 backdrop-blur-xl dark:border-slate-800/80 dark:bg-slate-950/70 md:px-7">
        <div className="flex min-w-0 items-center gap-3">
          <p className="truncate text-[13px] font-medium text-slate-950 dark:text-white">{viewDetails[view]}</p>
          <span className="hidden text-[11px] text-slate-400 dark:text-slate-500 sm:inline">Computer Vision · Project 1</span>
        </div>

        <div className="flex items-center gap-2">
          <div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-white/80 px-2.5 py-1 text-[11px] text-slate-600 dark:border-slate-800 dark:bg-slate-900/80 dark:text-slate-300 sm:flex">
            <span className={`h-1.5 w-1.5 rounded-full ${connected ? "bg-lime-600 dark:bg-lime-400" : "bg-amber-500 dark:bg-amber-400"}`} />
            <span>{connected ? "API online" : "API offline"}</span>
            {latency !== null ? <span className="tabular-nums text-slate-400 dark:text-slate-500">{latency} ms</span> : null}
          </div>
          <div className="hidden rounded-full border border-slate-200 bg-white/80 px-2.5 py-1 text-[11px] text-slate-600 dark:border-slate-800 dark:bg-slate-900/80 dark:text-slate-300 md:block">
            {summary?.total_images ?? "—"} images
          </div>
          <button
            type="button"
            onClick={onToggleTheme}
            className="grid h-8 w-8 place-items-center rounded-lg text-slate-600 transition hover:bg-white hover:text-slate-950 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
            aria-label={dark ? "Switch to light appearance" : "Switch to dark appearance"}
            title={dark ? "Switch to light appearance" : "Switch to dark appearance"}
            aria-pressed={dark}
          >
            {dark ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
      </header>

      <div className="border-b border-slate-200/80 bg-white/60 px-3 py-2 backdrop-blur dark:border-slate-800/80 dark:bg-slate-950/60 lg:hidden">
        <nav className="flex items-center gap-1 overflow-x-auto" aria-label="Workspace">
          {mobileItems.map((item) => {
            const active = item.id === view;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                aria-current={active ? "page" : undefined}
                className={`shrink-0 rounded-lg px-2.5 py-1.5 text-[11px] font-medium transition ${
                  active
                    ? "bg-white text-slate-950 shadow-sm ring-1 ring-slate-200 dark:bg-slate-800 dark:text-white dark:ring-slate-700"
                    : "text-slate-600 hover:bg-white/70 dark:text-slate-400 dark:hover:bg-slate-800/70 dark:hover:text-white"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </div>

      {!connected ? (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-200 bg-amber-50 px-5 py-2.5 text-[12px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-200 md:px-7">
          <span>
            <strong className="font-semibold">FastAPI is not reachable.</strong> Start it with{" "}
            <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[11px] dark:bg-amber-400/10">python -m uvicorn app.main:app --reload --app-dir backend</code>
          </span>
          <button type="button" onClick={onRetry} className="flex shrink-0 items-center gap-1.5 rounded-lg border border-amber-300 px-2.5 py-1 text-[11px] font-medium transition hover:bg-amber-100 dark:border-amber-400/30 dark:hover:bg-amber-400/10">
            <RefreshCw size={12} /> Retry
          </button>
        </div>
      ) : null}
    </>
  );
}
