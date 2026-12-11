import {
  Activity,
  BarChart3,
  Brain,
  ChartNoAxesCombined,
  ChevronRight,
  GitCompareArrows,
  LayoutDashboard,
  ScanFace,
  SlidersHorizontal,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";

export type AppView = "overview" | "phase1" | "phase2" | "phase3" | "phase4" | "phase5" | "phase6";

interface NavItem {
  id: AppView;
  label: string;
  sublabel?: string;
  icon: LucideIcon;
  live?: boolean;
}

const items: NavItem[] = [
  { id: "overview", label: "Overview", sublabel: "Project command center", icon: LayoutDashboard },
  { id: "phase1", label: "Face Detection", sublabel: "Live studio", icon: ScanFace, live: true },
  { id: "phase2", label: "Preprocessing & Split", sublabel: "Normalize · partition", icon: SlidersHorizontal },
  { id: "phase3", label: "PCA / Eigenfaces", sublabel: "Find the face space", icon: Brain },
  { id: "phase4", label: "Method A · Euclidean", sublabel: "Nearest-neighbor baseline", icon: GitCompareArrows },
  { id: "phase5", label: "Method B · SVM", sublabel: "Learned identity boundary", icon: Activity },
  { id: "phase6", label: "Evaluation & ROC", sublabel: "Prove the result", icon: ChartNoAxesCombined },
];

export function Sidebar({ view, onNavigate }: { view: AppView; onNavigate: (view: AppView) => void }) {
  return (
    <aside className="hidden w-[278px] shrink-0 border-r border-slate-200/80 bg-white/75 px-4 py-5 dark:border-slate-800 dark:bg-slate-950/70 lg:flex lg:flex-col">
      <div className="mb-9 flex items-center gap-3 px-3">
        <div className="grid h-10 w-10 place-items-center rounded-2xl bg-cyan-400 text-slate-950 shadow-lg shadow-cyan-500/20">
          <ScanFace size={23} strokeWidth={2.4} />
        </div>
        <div>
          <p className="text-sm font-bold tracking-tight text-slate-950 dark:text-white">CV Studio</p>
          <p className="text-[11px] font-medium uppercase tracking-[0.18em] text-slate-400">Face recognition lab</p>
        </div>
      </div>

      <div className="mb-3 px-3 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400">Workspace</div>
      <nav className="space-y-1.5">
        {items.map((item) => {
          const active = item.id === view || (view === "phase1" && item.id === "phase1");
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`group flex w-full items-center gap-3 rounded-2xl px-3 py-3 text-left transition ${active
                ? "bg-cyan-100 text-cyan-950 shadow-lg shadow-cyan-900/10 dark:bg-cyan-400 dark:text-slate-950"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-950 dark:text-slate-400 dark:hover:bg-slate-900 dark:hover:text-white"}`}
            >
              <Icon size={18} className={active ? "text-cyan-700 dark:text-slate-950" : "text-slate-400 group-hover:text-cyan-500"} />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2 text-[13px] font-semibold">
                  {item.label}
                  {item.live ? <span className={`rounded-full px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider ${active ? "bg-cyan-200 text-cyan-800 dark:bg-slate-950/10 dark:text-slate-950" : "bg-lime-100 text-lime-700 dark:bg-lime-400/10 dark:text-lime-300"}`}>Live</span> : null}
                </span>
                <span className={`mt-0.5 block truncate text-[10px] ${active ? "text-cyan-800 dark:text-slate-800" : "text-slate-400"}`}>{item.sublabel}</span>
              </span>
              {!item.live && item.id !== "overview" ? <ChevronRight size={14} className="text-slate-300 dark:text-slate-700" /> : null}
            </button>
          );
        })}
      </nav>

      <div className="mt-auto rounded-2xl border border-cyan-200 bg-cyan-50 p-4 dark:border-cyan-400/20 dark:bg-cyan-400/5">
        <div className="mb-2 flex items-center gap-2 text-cyan-700 dark:text-cyan-300"><BarChart3 size={16} /><span className="text-xs font-bold">Pipeline signal</span></div>
        <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">Detection is live. The downstream recognition workspaces are staged and ready for the next dataset handoff.</p>
      </div>
    </aside>
  );
}
