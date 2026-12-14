import { ArrowRight, ArrowUpRight, ScanFace } from "lucide-react";
import type { AppView } from "../components/Sidebar";
import type { DatasetSummary } from "../types/phase1";

const phases: Array<{ n: string; title: string; detail: string; view: AppView }> = [
  { n: "01", title: "Detect", detail: "Locate one face with the Haar cascade and skin fallback.", view: "phase1" },
  { n: "02", title: "Preprocess", detail: "Crop, equalize, mask, resize, and split the dataset.", view: "phase2" },
  { n: "03", title: "Project", detail: "Learn the PCA face space from training images only.", view: "phase3" },
  { n: "04", title: "Recognize", detail: "Match a projection to the gallery and reject unknowns.", view: "phase4" },
  { n: "05", title: "Train", detail: "Fit, calibrate, and save a classifier on the PCA features.", view: "phase5" },
  { n: "06", title: "Evaluate", detail: "Measure identity accuracy and open-set rejection.", view: "phase6" },
];

export function OverviewPage({ summary, onNavigate }: { summary: DatasetSummary | null; onNavigate: (view: AppView) => void }) {
  const perSubject = typeof summary?.images_per_subject === "number" ? summary.images_per_subject : null;
  return (
    <div className="mx-auto max-w-[1180px] space-y-9 px-5 py-8 md:px-7 md:py-10">
      <section>
        <span className="chip-accent">
          <span className="h-1.5 w-1.5 rounded-full bg-cyan-700 dark:bg-cyan-300" />
          Local research workbench
        </span>
        <h1 className="mt-4 max-w-3xl text-[32px] font-semibold leading-[1.15] tracking-tight text-slate-950 dark:text-white md:text-[38px]">
          Face recognition, measured.
        </h1>
        <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-slate-600 dark:text-slate-300">
          A six-phase computer vision pipeline: detect a face, normalize it, project it into an eigenface space,
          recognize it, and evaluate what the model gets right — including when it should say “unknown”.
        </p>
        <div className="mt-5 flex flex-wrap items-center gap-2">
          <button type="button" onClick={() => onNavigate("phase6")} className="btn-primary">
            Open evaluation <ArrowRight size={15} />
          </button>
          <button type="button" onClick={() => onNavigate("phase4")} className="btn-secondary">
            <ScanFace size={15} /> Recognize a face
          </button>
        </div>
      </section>

      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Identities" value={summary ? String(summary.subjects) : "—"} detail="Labeled subjects" />
        <Stat label="Images" value={summary ? String(summary.total_images) : "—"} detail="Full-color faces" />
        <Stat label="Per person" value={perSubject ? String(perSubject) : "—"} detail="Pose variations" />
        <Stat label="Pipeline" value="6" detail="Phases, one artifact chain" />
      </section>

      <section>
        <div className="mb-3 flex items-end justify-between">
          <div>
            <h2 className="text-[15px] font-semibold text-slate-950 dark:text-white">The pipeline</h2>
            <p className="mt-0.5 text-[12px] text-slate-500 dark:text-slate-400">Each phase writes an artifact the next one reads.</p>
          </div>
          <span className="hidden text-[11px] text-slate-400 sm:block">50 subjects · 750 images · 207 components</span>
        </div>
        <div className="grid gap-2 md:grid-cols-2">
          {phases.map((phase) => (
            <button
              key={phase.n}
              type="button"
              onClick={() => onNavigate(phase.view)}
              className="group flex items-start gap-3.5 rounded-2xl border border-slate-200 bg-white p-4 text-left shadow-panel transition hover:-translate-y-0.5 hover:border-cyan-300 hover:shadow-float dark:border-slate-800 dark:bg-slate-900 dark:shadow-none dark:hover:border-cyan-400/60"
            >
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-cyan-100 text-[11px] font-semibold text-cyan-800 dark:bg-cyan-400/15 dark:text-cyan-100">
                {phase.n}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block text-[13px] font-medium text-slate-950 dark:text-white">{phase.title}</span>
                <span className="mt-0.5 block text-[12px] leading-relaxed text-slate-500 dark:text-slate-400">{phase.detail}</span>
              </span>
              <ArrowUpRight size={15} className="mt-1 shrink-0 text-slate-300 transition group-hover:text-slate-700 dark:text-slate-600 dark:group-hover:text-cyan-300" />
            </button>
          ))}
        </div>
      </section>

      <section className="grid gap-3 lg:grid-cols-3">
        <article className="panel p-5">
          <h3 className="text-[13px] font-semibold text-slate-950 dark:text-white">What it does</h3>
          <ul className="mt-2 space-y-1.5 text-[12px] leading-relaxed text-slate-600 dark:text-slate-300">
            <li>Single-face detection with a fixed Haar prior.</li>
            <li>PCA learned from training data only.</li>
            <li>Closed-set identification and open-set rejection.</li>
          </ul>
        </article>
        <article className="panel p-5">
          <h3 className="text-[13px] font-semibold text-slate-950 dark:text-white">What it does not do</h3>
          <ul className="mt-2 space-y-1.5 text-[12px] leading-relaxed text-slate-600 dark:text-slate-300">
            <li>No landmark alignment or multi-face tracking.</li>
            <li>No deep embeddings or verification pairs.</li>
            <li>No training of the detector itself.</li>
          </ul>
        </article>
        <article className="panel p-5">
          <h3 className="text-[13px] font-semibold text-slate-950 dark:text-white">How to read results</h3>
          <ul className="mt-2 space-y-1.5 text-[12px] leading-relaxed text-slate-600 dark:text-slate-300">
            <li>Closed-set accuracy ignores rejection.</li>
            <li>FRR and FAR describe the acceptance gate.</li>
            <li>Calibration faces never enter final evaluation.</li>
          </ul>
        </article>
      </section>
    </div>
  );
}

function Stat({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="stat">
      <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</p>
      <p className="stat-value">{value}</p>
      <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">{detail}</p>
    </div>
  );
}
