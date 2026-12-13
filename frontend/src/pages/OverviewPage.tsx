import { ArrowRight, CheckCircle2, Database, Layers3, Play, ScanFace, Sparkles } from "lucide-react";
import type { AppView } from "../components/Sidebar";
import type { DatasetSummary } from "../types/phase1";

const phases = [
  { n: "01", title: "Detection", detail: "Locate the face", status: "LIVE", color: "border-cyan-300 bg-cyan-50 dark:border-cyan-400/20 dark:bg-cyan-400/5", icon: ScanFace },
  { n: "02", title: "Preprocessing", detail: "Normalize & split", status: "LIVE", color: "border-violet-300 bg-violet-50 dark:border-violet-400/20 dark:bg-violet-400/5", icon: Layers3 },
  { n: "03", title: "PCA / Eigenfaces", detail: "Learn the face space", status: "LIVE", color: "border-amber-300 bg-amber-50 dark:border-amber-400/20 dark:bg-amber-400/5", icon: Sparkles },
  { n: "04", title: "Euclidean 1-NN", detail: "Recognize + reject unknowns", status: "LIVE", color: "border-lime-300 bg-lime-50 dark:border-lime-400/20 dark:bg-lime-400/5", icon: CheckCircle2 },
  { n: "05", title: "SVM placeholder", detail: "Not implemented in current scope", status: "PLANNED", color: "border-violet-300 bg-violet-50 dark:border-violet-400/20 dark:bg-violet-400/5", icon: Sparkles },
  { n: "06", title: "Euclidean evaluation", detail: "Metrics, confusion & ROC", status: "LIVE", color: "border-rose-300 bg-rose-50 dark:border-rose-400/20 dark:bg-rose-400/5", icon: Database },
];

export function OverviewPage({ summary, onNavigate }: { summary: DatasetSummary | null; onNavigate: (view: AppView) => void }) {
  return <div className="mx-auto max-w-[1500px] space-y-6 p-5 md:p-8">
    <section className="relative overflow-hidden rounded-[28px] border border-cyan-200 bg-white p-7 text-slate-950 shadow-glow dark:border-slate-800 dark:bg-slate-950 dark:text-white md:p-10">
      <div className="absolute -right-24 -top-24 h-72 w-72 rounded-full bg-cyan-400/20 blur-3xl" />
      <div className="absolute -bottom-32 left-1/3 h-64 w-64 rounded-full bg-violet-500/10 blur-3xl" />
      <div className="relative max-w-3xl">
        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-cyan-300/30 bg-cyan-300/10 px-3 py-1.5 text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-lime-500 dark:bg-lime-300" /> Classic Euclidean + metrics
        </div>
        <h2 className="max-w-2xl text-3xl font-black tracking-tight md:text-5xl">Turn pixels into identity, one measurable phase at a time.</h2>
        <p className="mt-4 max-w-xl text-sm leading-relaxed text-slate-600 dark:text-slate-400 md:text-base">
          A focused computer-vision workbench for the Georgia Tech face dataset. Recognize faces with Euclidean 1-NN and evaluate held-out identity and unknown-rejection results.
        </p>
        <div className="mt-7 flex flex-wrap gap-3">
          <button onClick={() => onNavigate("phase1")} className="flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-3 text-xs font-bold text-slate-950 transition hover:bg-cyan-300"><Play size={15} fill="currentColor" /> Open detection studio</button>
          <button onClick={() => onNavigate("phase4")} className="flex items-center gap-2 rounded-xl border border-lime-300 px-4 py-3 text-xs font-bold text-lime-800 transition hover:bg-lime-50 dark:border-lime-400/30 dark:text-lime-300 dark:hover:bg-lime-400/10"><ArrowRight size={15} /> Open recognition studio</button>
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-3 text-xs font-semibold text-slate-600 dark:border-white/10 dark:text-slate-300"><Database size={15} className="text-cyan-600 dark:text-cyan-300" /> {summary?.total_images ?? 750} labeled images</div>
        </div>
      </div>
    </section>
    <section>
      <div className="mb-3 flex items-end justify-between">
        <div><p className="text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-300">From input to evidence</p><h2 className="mt-1 text-xl font-black tracking-tight text-slate-950 dark:text-white">The recognition pipeline</h2></div>
        <span className="hidden text-xs text-slate-400 md:block">Each phase produces the next phase’s artifact →</span>
      </div>
      <div className="grid gap-3 md:grid-cols-3 xl:grid-cols-6">
        {phases.map(({ n, title, detail, status, color, icon: Icon }, index) => <div key={n} className={`relative rounded-2xl border p-4 ${color}`}>
          <div className="mb-5 flex items-center justify-between">
            <span className="font-mono text-[11px] font-bold text-slate-400">PHASE {n}</span>
            <span className={`rounded-full px-2 py-1 text-[9px] font-black tracking-wider ${status === "LIVE" ? "bg-lime-100 text-lime-700 dark:bg-lime-400/10 dark:text-lime-300" : "bg-slate-200 text-slate-500 dark:bg-slate-800 dark:text-slate-400"}`}>{status}</span>
          </div>
          <Icon size={18} className="mb-5 text-slate-500" />
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">{title}</h3>
          <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{detail}</p>
          {index < phases.length - 1 ? <ArrowRight className="absolute -right-3 top-1/2 z-10 hidden rounded-full bg-white p-1 text-slate-400 shadow md:block dark:bg-slate-950" size={24} /> : null}
        </div>)}
      </div>
    </section>
    <section className="grid gap-4 md:grid-cols-3">
      <Metric label="Dataset coverage" value={String(summary?.subjects ?? "—")} detail={`subjects · ${typeof summary?.images_per_subject === "number" ? summary.images_per_subject : 15} images each`} />
      <Metric label="Ground truth width" value={`${summary?.gt_box_stats.width.mean.toFixed(0) ?? "—"} px`} detail="average labeled face width" />
      <Metric label="Ready now" value="Phases 1–4 & 6" detail="Detect, preprocess, project, recognize, evaluate." accent />
    </section>
  </div>;
}

function Metric({ label, value, detail, accent = false }: { label: string; value: string; detail: string; accent?: boolean }) {
  return <div className={`rounded-2xl border p-5 ${accent ? "border-cyan-200 bg-cyan-50 dark:border-cyan-400/20 dark:bg-cyan-400/5" : "border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"}`}>
    <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">{label}</p>
    <p className="mt-3 text-3xl font-black text-slate-950 dark:text-white">{value}</p>
    <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{detail}</p>
  </div>;
}
