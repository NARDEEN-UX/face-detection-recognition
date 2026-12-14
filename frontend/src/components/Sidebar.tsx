import {
  Brain,
  ChartNoAxesCombined,
  GitCompareArrows,
  LayoutDashboard,
  ScanFace,
  SlidersHorizontal as ModelSliders,
  SlidersHorizontal,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";

export type AppView = "overview" | "phase1" | "phase2" | "phase3" | "phase4" | "phase5" | "phase6";

interface NavItem {
  id: AppView;
  label: string;
  number?: string;
  icon: LucideIcon;
}

const items: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "phase1", label: "Detect", number: "01", icon: ScanFace },
  { id: "phase2", label: "Preprocess", number: "02", icon: SlidersHorizontal },
  { id: "phase3", label: "Eigenfaces", number: "03", icon: Brain },
  { id: "phase4", label: "Recognize", number: "04", icon: GitCompareArrows },
  { id: "phase5", label: "Train", number: "05", icon: ModelSliders },
  { id: "phase6", label: "Evaluate", number: "06", icon: ChartNoAxesCombined },
];

export function Sidebar({ view, onNavigate }: { view: AppView; onNavigate: (view: AppView) => void }) {
  return (
    <aside className="sticky top-0 hidden h-screen w-[248px] shrink-0 flex-col border-r border-slate-200/80 bg-white/55 backdrop-blur-xl dark:border-slate-800/80 dark:bg-slate-950/60 lg:flex">
      <div className="flex items-center gap-3 px-5 pb-7 pt-5">
        <div className="grid h-9 w-9 place-items-center rounded-xl bg-slate-950 text-cyan-200 shadow-panel dark:bg-cyan-300 dark:text-slate-950">
          <ScanFace size={18} strokeWidth={2} />
        </div>
        <div className="min-w-0">
          <p className="truncate text-[13px] font-semibold tracking-tight text-slate-950 dark:text-white">Face Lab</p>
          <p className="truncate text-[11px] text-slate-500 dark:text-slate-400">Computer Vision Studio</p>
        </div>
      </div>

      <div className="px-3">
        <p className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-500 dark:text-slate-500">Workspace</p>
        <nav className="space-y-0.5" aria-label="Workspace">
          {items.map((item) => {
            const active = item.id === view;
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                aria-current={active ? "page" : undefined}
                className={`group relative flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-[13px] transition ${
                  active
                    ? "bg-white font-medium text-slate-950 shadow-sm ring-1 ring-slate-200 dark:bg-slate-800 dark:text-white dark:ring-slate-700"
                    : "font-normal text-slate-600 hover:bg-white/70 hover:text-slate-950 dark:text-slate-400 dark:hover:bg-slate-800/60 dark:hover:text-white"
                }`}
              >
                {active ? <span className="absolute left-0 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-r-full bg-slate-950 dark:bg-cyan-300" /> : null}
                <Icon size={17} className={active ? "text-slate-950 dark:text-cyan-300" : "text-slate-500 group-hover:text-slate-700 dark:text-slate-500 dark:group-hover:text-slate-300"} strokeWidth={1.9} />
                <span className="min-w-0 flex-1 truncate">{item.label}</span>
                <span className={`text-[10px] tabular-nums ${active ? "text-slate-500 dark:text-slate-400" : "text-slate-400 dark:text-slate-600"}`}>{item.number ?? ""}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="mt-auto p-4">
        <div className="rounded-xl border border-slate-200/80 bg-white/70 p-3 dark:border-slate-800/80 dark:bg-slate-900/70">
          <div className="flex items-center gap-2 text-[11px] font-medium text-slate-700 dark:text-slate-200">
            <span className="h-1.5 w-1.5 rounded-full bg-lime-600 dark:bg-lime-400" />
            Local workspace
          </div>
          <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            Haar detection, PCA eigenfaces, and scikit-learn classifiers run on your machine.
          </p>
        </div>
        <p className="mt-3 px-1 text-[10px] text-slate-400 dark:text-slate-500">v0.1 · research build</p>
      </div>
    </aside>
  );
}
