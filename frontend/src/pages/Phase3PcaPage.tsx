import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Activity, CheckCircle, ChevronLeft, ChevronRight, Database, Gauge, Layers3, LoaderCircle, Save, ScanFace, Sigma, Target, UploadCloud } from "lucide-react";
import { getEigenfaces, getKAnalysis, getPhase3Summary, reconstructFace, reconstructUploadedFace, savePcaComponents } from "../api/phase3Client";
import { useStudioInput } from "../context/studioInputContext";
import type { EigenfacePage, KAnalysis, Phase3Summary, ReconstructionResponse } from "../types/phase3";

type PcaTab = "explorer" | "reconstruct" | "analysis";
const DatabaseIcon = Database;

function Panel({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <section className={`rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 ${className}`}>{children}</section>;
}

function Kpi({ label, value, detail, icon: Icon, color = "text-cyan-600 dark:text-cyan-300" }: { label: string; value: string; detail: string; icon: typeof Target; color?: string }) {
  return <Panel><div className="flex items-start justify-between"><div><p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className={`mt-2 text-2xl font-black tracking-tight ${color}`}>{value}</p><p className="mt-1 text-[11px] text-slate-400">{detail}</p></div><span className="grid h-8 w-8 place-items-center rounded-xl bg-cyan-50 text-cyan-600 dark:bg-cyan-400/10 dark:text-cyan-300"><Icon size={16} /></span></div></Panel>;
}

function TabButton({ active, label, icon: Icon, onClick }: { active: boolean; label: string; icon: typeof Layers3; onClick: () => void }) {
  return <button onClick={onClick} className={`flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-bold transition ${active ? "bg-slate-950 text-white dark:bg-cyan-400 dark:text-slate-950" : "text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"}`}><Icon size={15} />{label}</button>;
}

function ChartPanel({ title, subtitle, children, className = "" }: { title: string; subtitle: string; children: React.ReactNode; className?: string }) {
  return <Panel className={className}><h3 className="text-sm font-bold text-slate-900 dark:text-white">{title}</h3><p className="mt-1 text-[11px] text-slate-400">{subtitle}</p><div className="mt-3 h-[280px]">{children}</div></Panel>;
}

function ImagePanel({ title, image, subtitle }: { title: string; image?: string; subtitle?: string }) {
  return <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950"><div className="border-b border-slate-200 px-3 py-2 text-[10px] font-bold uppercase tracking-[0.15em] text-slate-500 dark:border-slate-800">{title}</div><div className="flex min-h-[190px] items-center justify-center p-3">{image ? <img src={image} alt={title} className="max-h-60 w-full rounded-xl object-contain" /> : <LoaderCircle size={22} className="animate-spin text-cyan-400" />}</div>{subtitle ? <p className="border-t border-slate-200 px-3 py-2 text-[10px] text-slate-400 dark:border-slate-800">{subtitle}</p> : null}</div>;
}

export function Phase3PcaPage({ onPipelineChanged }: { onPipelineChanged: () => void }) {
  const { file: sharedFile, setFile: setSharedFile, artifactId, setArtifactId } = useStudioInput();
  const [tab, setTab] = useState<PcaTab>("explorer");
  const [summary, setSummary] = useState<Phase3Summary | null>(null);
  const [eigenfaces, setEigenfaces] = useState<EigenfacePage | null>(null);
  const [page, setPage] = useState(0);
  const [analysis, setAnalysis] = useState<KAnalysis | null>(null);
  const [reconstruction, setReconstruction] = useState<ReconstructionResponse | null>(null);
  const [split, setSplit] = useState<"train" | "known_test" | "unknown">("train");
  const [index, setIndex] = useState(0);
  const [k, setK] = useState(207);
  const [recognitionK, setRecognitionK] = useState(207);
  const [uploadFile, setUploadFile] = useState<File | null>(sharedFile);
  const [busy, setBusy] = useState(true);
  const [savingK, setSavingK] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => { setUploadFile(sharedFile); }, [sharedFile]);
  useEffect(() => { setBusy(true); getPhase3Summary(artifactId).then((data) => { setSummary(data); setK(data.k_final); setRecognitionK(data.k_final); }).catch((e) => setError(e instanceof Error ? e.message : "PCA summary unavailable.")).finally(() => setBusy(false)); }, [artifactId]);
  useEffect(() => { if (tab !== "explorer" || !summary) return; getEigenfaces(page, 16, artifactId).then(setEigenfaces).catch((e) => setError(e instanceof Error ? e.message : "Eigenfaces unavailable.")); }, [tab, page, summary, artifactId]);
  useEffect(() => { if (tab !== "analysis" || !summary) return; setBusy(true); getKAnalysis(artifactId).then(setAnalysis).catch((e) => setError(e instanceof Error ? e.message : "PCA analysis unavailable.")).finally(() => setBusy(false)); }, [tab, summary, artifactId]);
  useEffect(() => {
    if (tab !== "reconstruct") return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setBusy(true);
      setError(null);
      const request = uploadFile
        ? reconstructUploadedFace(uploadFile, k, 0, artifactId)
        : reconstructFace(split, index, k, 0, artifactId);
      request.then((data) => { if (!cancelled) setReconstruction(data); })
        .catch((e) => { if (!cancelled) { setReconstruction(null); setError(e instanceof Error ? e.message : "Reconstruction unavailable."); } })
        .finally(() => { if (!cancelled) setBusy(false); });
    }, 180);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [tab, split, index, k, uploadFile, artifactId]);

  async function applyRecognitionK() {
    setSavingK(true);
    setError(null);
    setNotice(null);
    try {
      const saved = await savePcaComponents(recognitionK, artifactId);
      setArtifactId(saved.artifact_id);
      setRecognitionK(saved.k);
      onPipelineChanged();
      setNotice(`Saved K=${saved.k} in a temporary Phase 3 artifact. Canonical default artifacts were not changed.`);
      try {
        const updated = await getPhase3Summary(saved.artifact_id);
        setSummary(updated);
        setK(updated.k_final);
      } catch {
        setError("K was saved, but the refreshed PCA summary could not be loaded.");
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save the selected PCA component count.");
    } finally {
      setSavingK(false);
    }
  }

  const maxIndex = split === "train"
    ? Math.max(0, (summary?.n_train ?? 400) - 1)
    : split === "known_test"
      ? Math.max(0, (summary?.known_test_samples ?? 200) - 1)
      : Math.max(0, (summary?.unknown_samples ?? 150) - 1);
  const milestones = analysis?.suggested_k || summary ? { k90: analysis?.suggested_k.k90 ?? summary?.k90 ?? 0, k95: analysis?.suggested_k.k95 ?? summary?.k95 ?? 0, k99: analysis?.suggested_k.k99 ?? summary?.k99 ?? 0 } : { k90: 0, k95: 0, k99: 0 };
  return <div id="phase3-studio" className="mx-auto max-w-[1600px] space-y-5 p-5 md:p-8">
    <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
      <div><p className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-300"><span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Phase 3 · PCA / eigenfaces</p><h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Find the face space.</h2><p className="mt-2 max-w-2xl text-sm text-slate-500 dark:text-slate-400">Choose and save the PCA feature count used by every recognition method.</p></div>
      <div className="flex flex-wrap items-center gap-1 rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800 dark:bg-slate-900"><TabButton active={tab === "explorer"} label="Eigenfaces explorer" icon={Layers3} onClick={() => setTab("explorer")} /><TabButton active={tab === "reconstruct"} label="Reconstruction" icon={ScanFace} onClick={() => setTab("reconstruct")} /><TabButton active={tab === "analysis"} label="k analysis" icon={Activity} onClick={() => setTab("analysis")} /></div>
    </div>
    <Panel className="flex flex-wrap items-end justify-between gap-4">
      <div><h3 className="text-sm font-bold text-slate-900 dark:text-white">Recognition PCA components</h3><p className="mt-1 max-w-2xl text-[11px] text-slate-500 dark:text-slate-400">Saving K rebuilds the shared Phase 3 artifact. The selected K is then used for Euclidean and classifier training, evaluation, and recognition.</p></div>
      <div className="flex items-end gap-2">
        <label className="text-[10px] font-bold text-slate-500">K (1–{summary?.total_eigenfaces ?? "—"})<input type="number" min={1} max={summary?.total_eigenfaces} value={recognitionK} onChange={(event) => setRecognitionK(Number(event.target.value))} className="mt-1 block w-28 rounded-lg border border-slate-200 bg-white px-2 py-2 font-mono text-sm dark:border-slate-800 dark:bg-slate-950" /></label>
        <button type="button" onClick={() => void applyRecognitionK()} disabled={savingK || busy || !summary || recognitionK < 1 || recognitionK > summary.total_eigenfaces} className="flex items-center gap-2 rounded-xl bg-cyan-500 px-3 py-2.5 text-xs font-bold text-slate-950 disabled:cursor-not-allowed disabled:opacity-50">{savingK ? <LoaderCircle size={14} className="animate-spin" /> : <Save size={14} />}{savingK ? "Saving…" : "Save K"}</button>
      </div>
    </Panel>
    {notice ? <div role="status" className="rounded-xl border border-lime-200 bg-lime-50 px-4 py-3 text-xs text-lime-700 dark:border-lime-400/20 dark:bg-lime-400/5 dark:text-lime-300">{notice}</div> : null}
    {error ? <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-semibold text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/5 dark:text-rose-300"><span>{error}</span><button onClick={() => setError(null)}>Dismiss</button></div> : null}
    {tab === "explorer" ? <ExplorerTab summary={summary} eigenfaces={eigenfaces} page={page} setPage={setPage} milestones={milestones} /> : null}
    {tab === "reconstruct" ? <ReconstructionTab summary={summary} reconstruction={reconstruction} split={split} setSplit={(value) => { setSplit(value); setIndex(0); }} index={index} setIndex={setIndex} maxIndex={maxIndex} k={k} setK={setK} busy={busy} uploadFile={uploadFile} onUpload={(file) => { setUploadFile(file); setSharedFile(file); }} /> : null}
    {tab === "analysis" ? <AnalysisTab summary={summary} analysis={analysis} milestones={milestones} busy={busy} /> : null}
  </div>;
}

function ExplorerTab({ summary, eigenfaces, page, setPage, milestones }: { summary: Phase3Summary | null; eigenfaces: EigenfacePage | null; page: number; setPage: (value: number) => void; milestones: { k90: number; k95: number; k99: number } }) {
  const verification = summary?.svd_verification;
  const total = eigenfaces?.total ?? summary?.total_eigenfaces ?? 398;
  const pageCount = Math.max(1, Math.ceil(total / (eigenfaces?.page_size ?? 16)));
  const selectedK = summary?.k_final ?? 207;
  const pixelDim = summary?.pixel_dim ?? 6144;
  return <div className="space-y-4">
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <Kpi label="Training set" value={`${summary?.n_train ?? 400} × ${pixelDim}`} detail="faces × pixels" icon={DatabaseIcon} />
      <Kpi label="Total eigenfaces" value={String(total)} detail="rank N − 1" icon={Layers3} color="text-violet-600 dark:text-violet-300" />
      <Kpi label="Selected K_FINAL" value={`k=${selectedK}`} detail={`${(summary?.variance_kept_pct ?? 0).toFixed(1)}% variance · ${(pixelDim / Math.max(1, selectedK)).toFixed(1)}× compression`} icon={Target} color="text-lime-600 dark:text-lime-300" />
      <Kpi label="Variance milestones" value={`${milestones.k90} / ${milestones.k95} / ${milestones.k99}`} detail="90% / 95% / 99% variance" icon={Gauge} color="text-amber-600 dark:text-amber-300" />
    </div>
    <Panel>
      <div className="mb-3 flex items-center justify-between"><div><h3 className="text-sm font-bold text-slate-900 dark:text-white">From-scratch PCA vs. NumPy SVD</h3><p className="mt-1 text-[11px] text-slate-400">Training data only · eigenfaces are unit-normalized.</p></div><span className="flex items-center gap-1 rounded-full bg-lime-100 px-2 py-1 text-[10px] font-bold text-lime-700 dark:bg-lime-400/10 dark:text-lime-300"><CheckIcon /> Verified</span></div>
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5"><Verify label="Components kept" value={String(verification?.components_kept ?? total)} /><Verify label="Max relative eigenvalue diff" value={formatScientific(verification?.max_rel_eigenvalue_diff)} /><Verify label="Min |cosine| top 20" value={verification?.min_abs_cosine_top20?.toFixed(5) ?? "—"} /><Verify label="Orthonormality error" value={formatScientific(verification?.orthonormality_error)} /><Verify label="Full reconstruction error" value={formatScientific(verification?.max_full_reconstruction_error)} /></div>
    </Panel>
    <div className="grid gap-4 xl:grid-cols-[220px_minmax(0,1fr)]">
      <Panel><h3 className="text-sm font-bold text-slate-900 dark:text-white">Train mean face</h3><p className="mt-1 text-[11px] text-slate-400">The center of the training face space.</p><div className="mt-4 rounded-xl bg-slate-100 p-3 dark:bg-slate-950"><img src={summary?.mean_face} alt="Mean training face" className="mx-auto max-h-72 object-contain" /></div></Panel>
      <Panel>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div><h3 className="text-sm font-bold text-slate-900 dark:text-white">Eigenface gallery</h3><p className="mt-1 text-[11px] text-slate-400">16 components per page · {total} total.</p></div>
          <div className="flex items-center gap-2">
            <button onClick={() => setPage(Math.max(0, page - 1))} disabled={page === 0} aria-label="Previous eigenface page" className="grid h-8 w-8 place-items-center rounded-lg border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronLeft size={15} /></button>
            <label className="flex items-center gap-1 font-mono text-[10px] text-slate-400">Page <select value={page} onChange={(event) => setPage(Number(event.target.value))} aria-label="Jump to eigenface page" className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-slate-700 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200">{Array.from({ length: pageCount }, (_, index) => <option key={index} value={index}>{index + 1}</option>)}</select> / {pageCount}</label>
            <button onClick={() => setPage(Math.min(pageCount - 1, page + 1))} disabled={page >= pageCount - 1} aria-label="Next eigenface page" className="grid h-8 w-8 place-items-center rounded-lg border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronRight size={15} /></button>
          </div>
        </div>
        {eigenfaces ? <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">{eigenfaces.faces.map((face) => <div key={face.index} className="rounded-xl border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950"><img src={face.image} alt={`Eigenface ${face.index}`} className="aspect-[2/3] w-full object-contain" /><p className="mt-2 text-[10px] font-bold text-slate-700 dark:text-slate-200">Eigenface #{face.index}</p><p className="font-mono text-[9px] text-slate-400">{face.variance_pct.toFixed(3)}% variance</p></div>)}</div> : <div className="grid min-h-64 place-items-center"><LoaderCircle className="animate-spin text-cyan-400" /></div>}
      </Panel>
    </div>
  </div>;
}

function Verify({ label, value }: { label: string; value: string }) { return <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-1 font-mono text-xs font-bold text-slate-800 dark:text-slate-100">{value}</p></div>; }
function formatScientific(value?: number) { return value === undefined ? "—" : value.toExponential(2); }
function CheckIcon() { return <CheckCircle size={12} />; }

function ReconstructionTab({ summary, reconstruction, split, setSplit, index, setIndex, maxIndex, k, setK, busy, uploadFile, onUpload }: { summary: Phase3Summary | null; reconstruction: ReconstructionResponse | null; split: "train" | "known_test" | "unknown"; setSplit: (value: "train" | "known_test" | "unknown") => void; index: number; setIndex: (value: number) => void; maxIndex: number; k: number; setK: (value: number) => void; busy: boolean; uploadFile: File | null; onUpload: (file: File | null) => void }) {
  const coeffs = reconstruction?.projection_coeffs.map((value, component) => ({ component: component + 1, value, used: component < k ? value : 0, discarded: component < k ? 0 : value })) || [];
  const setLabel = uploadFile ? "Uploaded image" : split === "known_test" ? "Known test" : split === "unknown" ? "Unknown test" : "Train";
  const maxK = summary?.total_eigenfaces ?? 398;
  const presets = [
    { value: 5, label: "k=5" },
    { value: 20, label: "k=20" },
    { value: summary?.k_final ?? 207, label: `k=${summary?.k_final ?? 207} · Final` },
    { value: summary?.k90 ?? 1, label: `k=${summary?.k90 ?? "—"} · 90%` },
    { value: summary?.k95 ?? 1, label: `k=${summary?.k95 ?? "—"} · 95%` },
    { value: maxK, label: `k=${maxK} · Max` },
  ];
  return <div className="space-y-4">
    <div className="grid gap-4 xl:grid-cols-[330px_minmax(0,1fr)]">
      <Panel>
        <div className="mb-4 flex items-center gap-2"><SlidersIcon /><h3 className="text-sm font-bold text-slate-900 dark:text-white">Reconstruction controls</h3></div>
        <label className="block text-[10px] font-bold text-slate-500">Dataset split
          <select value={split} disabled={Boolean(uploadFile)} onChange={(event) => setSplit(event.target.value as typeof split)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-xs disabled:opacity-50 dark:border-slate-800 dark:bg-slate-950">
            <option value="train">Train</option><option value="known_test">Known test</option><option value="unknown">Unknown</option>
          </select>
        </label>
        <div className={`mt-4 ${uploadFile ? "opacity-50" : ""}`}>
          <label className="block text-[10px] font-bold text-slate-500"><span className="flex justify-between"><span>Face index</span><span className="font-mono text-cyan-600 dark:text-cyan-300">{index + 1}</span></span>
            <input type="range" min={0} max={maxIndex} value={index} disabled={Boolean(uploadFile)} onChange={(event) => setIndex(Number(event.target.value))} className="mt-1 w-full accent-cyan-400" />
          </label>
          <div className="mt-2 flex items-center justify-between">
            <button onClick={() => setIndex(Math.max(0, index - 1))} disabled={Boolean(uploadFile) || index === 0} className="rounded-lg border border-slate-200 p-1.5 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronLeft size={14} /></button>
            <span className="text-[10px] text-slate-400">{setLabel} face {index + 1}</span>
            <button onClick={() => setIndex(Math.min(maxIndex, index + 1))} disabled={Boolean(uploadFile) || index === maxIndex} className="rounded-lg border border-slate-200 p-1.5 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronRight size={14} /></button>
          </div>
        </div>
        <label className="mt-4 block text-[10px] font-bold text-slate-500"><span className="flex justify-between"><span>Components k</span><span className="font-mono text-cyan-600 dark:text-cyan-300">{k}</span></span>
          <input type="range" min={1} max={maxK} value={k} onChange={(event) => setK(Number(event.target.value))} className="mt-1 w-full accent-cyan-400" />
        </label>
        <div className="mt-3 flex flex-wrap gap-1.5">{presets.map(({ value, label }) => <button key={label} onClick={() => setK(value)} className={`rounded-lg px-2 py-1 text-[10px] font-bold ${k === value ? "bg-cyan-400 text-slate-950" : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300"}`}>{label}</button>)}</div>
        <div className="mt-4 rounded-xl border border-dashed border-slate-300 p-3 dark:border-slate-700">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-600 dark:text-slate-300"><UploadCloud size={15} className="text-cyan-500" />{uploadFile ? uploadFile.name : "Use the shared Phase 1 image or upload one"}</div>
          <div className="mt-2 flex items-center gap-2">
            <label className="cursor-pointer text-[10px] font-bold text-cyan-700 hover:text-cyan-500 dark:text-cyan-300">Choose image<input type="file" accept="image/*" className="hidden" onChange={(event) => onUpload(event.target.files?.[0] || null)} /></label>
            {uploadFile ? <button onClick={() => onUpload(null)} className="text-[10px] font-semibold text-slate-500 hover:text-rose-500">Use dataset face</button> : null}
          </div>
        </div>
        {busy ? <p className="mt-4 flex items-center gap-2 text-[10px] text-cyan-500"><LoaderCircle size={13} className="animate-spin" /> Reconstructing…</p> : null}
      </Panel>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {reconstruction ? <>
          <ImagePanel title="Mean face (train)" image={summary?.mean_face} />
          <ImagePanel title={`Original · ${setLabel}${uploadFile ? "" : ` #${index + 1}`}`} image={reconstruction.original} />
          <ImagePanel title={`Reconstruction · k=${k}`} image={reconstruction.reconstruction} subtitle={`${reconstruction.variance_kept_pct.toFixed(1)}% variance kept`} />
          <ImagePanel title="|Error| map" image={reconstruction.abs_error} subtitle={`MSE ${reconstruction.mse.toFixed(5)}`} />
        </> : <Panel className="col-span-full grid min-h-[300px] place-items-center">{busy ? <LoaderCircle className="animate-spin text-cyan-400" /> : <p className="text-sm text-slate-400">Choose a dataset face or upload an image to reconstruct.</p>}</Panel>}
      </div>
    </div>
    {reconstruction ? <ChartPanel title="Projection coefficients" subtitle="First 40 PCA weights · used components are cyan, discarded components are muted"><ResponsiveContainer width="100%" height="100%"><BarChart data={coeffs}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="component" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Bar dataKey="used" name="Used" fill="#22d3ee" /><Bar dataKey="discarded" name="Discarded" fill="#64748b" /></BarChart></ResponsiveContainer></ChartPanel> : null}
  </div>;
}

function SlidersIcon() { return <Sigma size={17} className="text-cyan-500" />; }

function AnalysisTab({ summary, analysis, milestones, busy }: { summary: Phase3Summary | null; analysis: KAnalysis | null; milestones: { k90: number; k95: number; k99: number }; busy: boolean }) {
  if (!analysis) return <Panel className="grid min-h-[500px] place-items-center"><div className="text-center"><LoaderCircle className="mx-auto animate-spin text-cyan-400" size={30} /><p className="mt-3 text-sm font-bold text-slate-700 dark:text-slate-200">{busy ? "Loading PCA diagnostics…" : "Analysis unavailable"}</p></div></Panel>;
  const variance = analysis.cumulative_variance;
  const bestLooAccuracy = analysis.loo_accuracy_curves.find(({ k }) => k === analysis.suggested_k.k_best)?.skip_0;
  const unknownScatter = analysis.scatter_pc1_pc2.unknown.map(([x, y], index) => ({ x, y, label: `unknown ${index + 1}` }));
  const knownTrain = analysis.scatter_pc1_pc2.subjects.flatMap((subject) => subject.train.map(([x, y]) => ({ x, y, subject: `s${String(subject.subject).padStart(2, "0")}` })));
  const knownTest = analysis.scatter_pc1_pc2.subjects.flatMap((subject) => subject.known_test.map(([x, y]) => ({ x, y, subject: `s${String(subject.subject).padStart(2, "0")}` })));
  return <div className="space-y-4"><div className="grid gap-4 xl:grid-cols-2"><ChartPanel title="Cumulative explained variance" subtitle="Reference lines mark the final and milestone choices"><ResponsiveContainer width="100%" height="100%"><LineChart data={variance}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="k" type="number" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis domain={[0, 100]} tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Line dataKey="variance_pct" name="Variance %" stroke="#22d3ee" dot={false} strokeWidth={2} /><ReferenceLine x={summary?.k_final ?? 207} stroke="#a3e635" strokeDasharray="4 4" label="Final" /><ReferenceLine x={milestones.k90} stroke="#fbbf24" strokeDasharray="4 4" label="90%" /><ReferenceLine x={milestones.k95} stroke="#f97316" strokeDasharray="4 4" label="95%" /><ReferenceLine x={milestones.k99} stroke="#f43f5e" strokeDasharray="4 4" label="99%" /></LineChart></ResponsiveContainer></ChartPanel><ChartPanel title="Reconstruction MSE" subtitle="Lower is better · log-like curve shown on a linear axis"><ResponsiveContainer width="100%" height="100%"><LineChart data={analysis.mse_curves}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="k" type="number" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Line dataKey="train" name="Train" stroke="#22d3ee" dot={false} /><Line dataKey="known_test" name="Known test" stroke="#a78bfa" dot={false} /><Line dataKey="unknown" name="Unknown" stroke="#fbbf24" dot={false} /></LineChart></ResponsiveContainer></ChartPanel><ChartPanel title="Train-only LOO 1-NN accuracy" subtitle="No test data is used to select k"><ResponsiveContainer width="100%" height="100%"><LineChart data={analysis.loo_accuracy_curves}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="k" type="number" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis domain={[0, 100]} tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Line dataKey="skip_0" name="Skip 0" stroke="#22d3ee" dot={false} /><Line dataKey="skip_1" name="Skip 1" stroke="#a78bfa" dot={false} /><Line dataKey="skip_3" name="Skip 3" stroke="#fb7185" dot={false} /><ReferenceLine x={analysis.suggested_k.k_best} stroke="#a3e635" strokeDasharray="4 4" label={`Best k=${analysis.suggested_k.k_best}`} /></LineChart></ResponsiveContainer></ChartPanel><ChartPanel title="2D PCA feature space" subtitle="Circles=train · crosses=known test · triangles=unknown"><ResponsiveContainer width="100%" height="100%"><ScatterChart><CartesianGrid stroke="var(--chart-grid)" /><XAxis type="number" dataKey="x" name="PC1" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis type="number" dataKey="y" name="PC2" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><ZAxis range={[30, 30]} /><Tooltip cursor={{ strokeDasharray: "3 3" }} /><Scatter name="Unknown" data={unknownScatter} fill="#94a3b8" shape="triangle" /><Scatter name="Train" data={knownTrain} fill="#22d3ee" /><Scatter name="Known test" data={knownTest} fill="#f97316" shape="cross" /></ScatterChart></ResponsiveContainer></ChartPanel></div><Panel><h3 className="text-sm font-bold text-slate-900 dark:text-white">Selection summary</h3><div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-5"><SummaryCell label="90% variance" value={`k=${analysis.suggested_k.k90}`} /><SummaryCell label="95% variance" value={`k=${analysis.suggested_k.k95}`} /><SummaryCell label="99% variance" value={`k=${analysis.suggested_k.k99}`} /><SummaryCell label="Best LOO accuracy" value={`k=${analysis.suggested_k.k_best} · ${bestLooAccuracy == null ? "—" : `${bestLooAccuracy.toFixed(1)}%`}`} /><SummaryCell label="Final PCA" value={`k=${summary?.k_final ?? 207}, skip=${summary?.skip_final ?? 0}`} /></div></Panel></div>;
}

function SummaryCell({ label, value }: { label: string; value: string }) { return <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-3 dark:border-slate-800 dark:bg-slate-950"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-1 text-sm font-black text-slate-800 dark:text-slate-100">{value}</p></div>; }
