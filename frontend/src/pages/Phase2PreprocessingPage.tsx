import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, Database, Dices, FileImage, FlaskConical, LoaderCircle, Save, SlidersHorizontal, Split, UploadCloud } from "lucide-react";
import { applyPhase2Pipeline, getPhase2Preview, getPhase2SplitPreview, getPhase2Summary } from "../api/phase2Client";
import { useStudioInput } from "../context/studioInputContext";
import type { Phase2Prep, Phase2Preview, Phase2Split, Phase2SplitPreview, Phase2Summary } from "../types/phase2";

type Phase2Tab = "pipeline" | "split";

const FINAL_PREP: Phase2Prep = { margin: 0, width: 64, height: 96, he: "none", clip: 2, tile: 4, blur: 0, mask: true, mask_scale: 1, norm: "scale01" };

function Panel({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <section className={`rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 ${className}`}>{children}</section>;
}

function Kpi({ label, value, detail, color = "text-cyan-600 dark:text-cyan-300" }: { label: string; value: string; detail: string; color?: string }) {
  return <Panel><p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className={`mt-2 text-2xl font-black tracking-tight ${color}`}>{value}</p><p className="mt-1 text-[11px] text-slate-400">{detail}</p></Panel>;
}

function TabButton({ active, label, icon: Icon, onClick }: { active: boolean; label: string; icon: typeof SlidersHorizontal; onClick: () => void }) {
  return <button onClick={onClick} className={`flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-bold transition ${active ? "bg-slate-950 text-white dark:bg-cyan-400 dark:text-slate-950" : "text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"}`}><Icon size={15} />{label}</button>;
}

function ImageCard({ title, image, subtitle }: { title: string; image?: string; subtitle?: string }) {
  return <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950"><div className="border-b border-slate-200 px-3 py-2 text-[10px] font-bold uppercase tracking-[0.15em] text-slate-500 dark:border-slate-800">{title}</div><div className="flex min-h-[150px] items-center justify-center p-3">{image ? <img src={image} alt={title} className="max-h-52 w-full rounded-xl object-contain" /> : <LoaderCircle size={22} className="animate-spin text-cyan-400" />}</div>{subtitle ? <p className="border-t border-slate-200 px-3 py-2 text-[10px] text-slate-400 dark:border-slate-800">{subtitle}</p> : null}</div>;
}

function Stat({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-1 font-mono text-xs font-bold text-slate-800 dark:text-slate-100">{value}</p></div>;
}

export function Phase2PreprocessingPage({ onPipelineChanged }: { onPipelineChanged: () => void }) {
  const { file: sharedFile, setFile: setSharedFile, artifactId, setArtifactId } = useStudioInput();
  const [tab, setTab] = useState<Phase2Tab>("pipeline");
  const [summary, setSummary] = useState<Phase2Summary | null>(null);
  const [preview, setPreview] = useState<Phase2Preview | null>(null);
  const [splitPreview, setSplitPreview] = useState<Phase2SplitPreview | null>(null);
  const [prep, setPrep] = useState<Phase2Prep>(FINAL_PREP);
  const [subject, setSubject] = useState(1);
  const [imgNo, setImgNo] = useState(1);
  const [customFile, setCustomFile] = useState<File | null>(sharedFile);
  const [busy, setBusy] = useState(true);
  const [splitBusy, setSplitBusy] = useState(false);
  const [applyBusy, setApplyBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [appliedNotice, setAppliedNotice] = useState<string | null>(null);
  const [split, setSplit] = useState<Phase2Split>({ n_unknown: 6, n_train: 12, seed: 0, mode: "random" });

  useEffect(() => { setCustomFile(sharedFile); }, [sharedFile]);

  useEffect(() => {
    getPhase2Summary(artifactId).then((data) => {
      setSummary(data);
      setSplit(data.split);
      setPrep({ ...data.prep, he: "none", norm: "scale01", mask: true });
    }).catch((e) => setError(e instanceof Error ? e.message : "Phase 2 summary unavailable."));
  }, [artifactId]);

  useEffect(() => {
    if (customFile) return;
    setBusy(true);
    const timer = window.setTimeout(() => {
      getPhase2Preview({ subject, img_no: imgNo, ...prep, artifact_id: artifactId }).then(setPreview).catch((e) => setError(e instanceof Error ? e.message : "Could not load preprocessing preview.")).finally(() => setBusy(false));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [subject, imgNo, prep, customFile, artifactId]);

  useEffect(() => {
    if (!customFile) return;
    setBusy(true);
    getPhase2Preview(customFile, prep, artifactId).then(setPreview).catch((e) => setError(e instanceof Error ? e.message : "Could not preprocess uploaded image.")).finally(() => setBusy(false));
  }, [customFile, prep, artifactId]);

  useEffect(() => {
    if (tab !== "split") return;
    setSplitBusy(true);
    const timer = window.setTimeout(() => { getPhase2SplitPreview(split, artifactId).then(setSplitPreview).catch((e) => setError(e instanceof Error ? e.message : "Split preview unavailable.")).finally(() => setSplitBusy(false)); }, 220);
    return () => window.clearTimeout(timer);
  }, [tab, split, artifactId]);

  const updatePrep = <K extends keyof Phase2Prep>(key: K, value: Phase2Prep[K]) => {
    if (key === "he" || key === "norm" || key === "mask" || key === "clip" || key === "tile") return;
    setAppliedNotice(null);
    setPrep((current) => ({ ...current, [key]: value }));
  };
  const clearCustomFile = () => { setCustomFile(null); setSharedFile(null); };
  const chooseCustomFile = (file: File | null) => { setCustomFile(file); setSharedFile(file); };
  async function applySplit() {
    setApplyBusy(true);
    setError(null);
    setAppliedNotice(null);
    try {
      const result = await applyPhase2Pipeline(prep, split, artifactId);
      setArtifactId(result.artifact_id);
      setSummary((current) => current ? { ...current, split: result.split, counts: result.counts } : current);
      onPipelineChanged();
      setAppliedNotice(
        `Saved a temporary Phase 2/3 pipeline: ${result.counts.train} train, ${result.counts.known_test} known-test, ${result.counts.unknown_test} unknown, K=${result.k}. The canonical defaults remain unchanged.`,
      );
      try {
        setSummary(await getPhase2Summary(result.artifact_id));
      } catch {
        setError("The split was saved, but the refreshed dataset summary could not be loaded.");
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not apply the split.");
    } finally {
      setApplyBusy(false);
    }
  }
  const randomFace = () => { clearCustomFile(); setSubject(1 + Math.floor(Math.random() * 50)); setImgNo(1 + Math.floor(Math.random() * 15)); };
  const hasCustomPipeline = Boolean(summary && (
    prep.margin !== summary.prep.margin || prep.width !== summary.prep.width || prep.height !== summary.prep.height ||
    prep.blur !== summary.prep.blur || prep.mask_scale !== summary.prep.mask_scale ||
    split.n_unknown !== summary.split.n_unknown || split.n_train !== summary.split.n_train ||
    split.seed !== summary.split.seed || split.mode !== summary.split.mode
  ));
  const histData = useMemo(() => preview ? preview.gray_hist.map((gray, index) => ({ gray, equalized: preview.eq_hist[index], value: index })) : [], [preview]);
  const cdfData = useMemo(() => preview ? preview.cdf_before.map((before, index) => ({ value: index, before, after: preview.cdf_after[index], ideal: index / 255 })) : [], [preview]);

  return <div id="phase2-studio" className="mx-auto max-w-[1600px] space-y-5 p-5 md:p-8">
    <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between"><div><p className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-300"><span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Phase 2 · preprocessing & split</p><h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Turn pixels into stable features.</h2><p className="mt-2 max-w-2xl text-sm text-slate-500 dark:text-slate-400">Adjust crop geometry and blur to preview their effect on the saved preprocessing pipeline.</p></div><div className="flex flex-wrap items-center gap-1 rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800 dark:bg-slate-900"><TabButton active={tab === "pipeline"} label="Pipeline inspector" icon={SlidersHorizontal} onClick={() => setTab("pipeline")} /><TabButton active={tab === "split"} label="Split studio" icon={Split} onClick={() => setTab("split")} /></div></div>
    {error ? <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-semibold text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/5 dark:text-rose-300"><span>{error}</span><button onClick={() => setError(null)}>Dismiss</button></div> : null}
    {tab === "pipeline" && customFile ? <div className="flex items-center gap-2 rounded-xl border border-cyan-200 bg-cyan-50 px-4 py-3 text-xs text-cyan-800 dark:border-cyan-400/20 dark:bg-cyan-400/5 dark:text-cyan-200"><FileImage size={15} /><span>Shared pipeline input: <strong>{customFile.name}</strong> · this image stays active across Phases 1–3 until you choose another image.</span></div> : null}
    {hasCustomPipeline && !appliedNotice ? <p className="rounded-xl border border-amber-300/50 bg-amber-50 px-4 py-3 text-xs text-amber-800 dark:border-amber-300/20 dark:bg-amber-300/10 dark:text-amber-200">Custom settings are preview-only until you save them as a temporary pipeline from Split studio.</p> : null}
    {tab === "pipeline" ? <PipelineTab subject={subject} imgNo={imgNo} setSubject={(value) => { clearCustomFile(); setSubject(value); }} setImgNo={(value) => { clearCustomFile(); setImgNo(value); }} randomFace={randomFace} customFile={customFile} setCustomFile={chooseCustomFile} prep={prep} updatePrep={updatePrep} reset={() => setPrep(FINAL_PREP)} preview={preview} busy={busy} histData={histData} cdfData={cdfData} /> : null}
    {tab === "split" ? <SplitTab summary={summary} split={split} setSplit={(update) => { setAppliedNotice(null); setSplit(update); }} preview={splitPreview} busy={splitBusy} applyBusy={applyBusy} appliedNotice={appliedNotice} hasCustomPipeline={hasCustomPipeline} onApply={() => void applySplit()} /> : null}
  </div>;
}

function PipelineTab({ subject, imgNo, setSubject, setImgNo, randomFace, customFile, setCustomFile, prep, updatePrep, reset, preview, busy, histData, cdfData }: { subject: number; imgNo: number; setSubject: (value: number) => void; setImgNo: (value: number) => void; randomFace: () => void; customFile: File | null; setCustomFile: (file: File | null) => void; prep: Phase2Prep; updatePrep: <K extends keyof Phase2Prep>(key: K, value: Phase2Prep[K]) => void; reset: () => void; preview: Phase2Preview | null; busy: boolean; histData: Array<{ value: number; gray: number; equalized: number }>; cdfData: Array<{ value: number; before: number; after: number; ideal: number }> }) {
  return <div className="grid gap-5 xl:grid-cols-[330px_minmax(0,1fr)]"><aside className="space-y-4"><Panel><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Input source</h3><button onClick={randomFace} className="flex items-center gap-1 rounded-lg border border-cyan-200 px-2 py-1 text-[10px] font-bold text-cyan-700 dark:border-cyan-400/20 dark:text-cyan-300"><Dices size={12} /> Random face</button></div><div className="grid grid-cols-2 gap-2"><label className="text-[10px] font-bold text-slate-500">Subject<select value={subject} onChange={(e) => setSubject(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-xs dark:border-slate-800 dark:bg-slate-950">{Array.from({ length: 50 }, (_, i) => i + 1).map((value) => <option key={value} value={value}>s{String(value).padStart(2, "0")}</option>)}</select></label><label className="text-[10px] font-bold text-slate-500">Image<select value={imgNo} onChange={(e) => setImgNo(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-xs dark:border-slate-800 dark:bg-slate-950">{Array.from({ length: 15 }, (_, i) => i + 1).map((value) => <option key={value} value={value}>Image {String(value).padStart(2, "0")}</option>)}</select></label></div><label className="mt-3 flex cursor-pointer items-center gap-2 rounded-xl border border-dashed border-slate-300 p-3 text-xs font-semibold text-slate-600 transition hover:border-cyan-300 dark:border-slate-700 dark:text-slate-300"><UploadCloud size={17} className="text-cyan-500" /><span className="min-w-0 flex-1 truncate">{customFile?.name || "Upload custom image"}</span><input type="file" accept="image/*" className="hidden" onChange={(e) => setCustomFile(e.target.files?.[0] || null)} /></label><p className="mt-2 text-[10px] text-slate-400">Dataset previews use the notebook's detection dataframe, including explicit GT fallback for missed labels.</p></Panel><Panel><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Preprocessing controls</h3><button onClick={reset} className="text-[10px] font-bold text-cyan-600 hover:text-cyan-400">Reset adjustable settings</button></div><Range label="Crop margin" value={prep.margin} min={-0.1} max={0.3} step={0.05} onChange={(value) => updatePrep("margin", value)} /><div className="grid grid-cols-2 gap-2"><Range label="Width" value={prep.width} min={32} max={128} step={8} onChange={(value) => updatePrep("width", value)} /><Range label="Height" value={prep.height} min={32} max={160} step={8} onChange={(value) => updatePrep("height", value)} /></div><Range label="Gaussian blur" value={prep.blur} min={0} max={3} step={0.25} onChange={(value) => updatePrep("blur", value)} />{prep.mask ? <Range label="Mask scale" value={prep.mask_scale} min={0.7} max={1.2} step={0.05} onChange={(value) => updatePrep("mask_scale", value)} /> : null}</Panel></aside><main className="min-w-0 space-y-4">{busy && preview ? <p className="flex items-center gap-2 text-[10px] text-cyan-600 dark:text-cyan-300"><LoaderCircle size={13} className="animate-spin" /> Applying preprocessing settings…</p> : null}{preview ? <><div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4"><ImageCard title="1) Detected face crop (+margin)" image={preview.crop} subtitle={preview.source.used_gt ? "Ground-truth fallback box" : "Auto Hybrid detection"} /><ImageCard title="2) Grayscale + resize" image={preview.gray_resized} subtitle={`${preview.prep.width} × ${preview.prep.height}`} /><ImageCard title="3) Equalization" image={preview.equalized} subtitle={`${preview.prep.he.toUpperCase()} · std ${preview.stats.gray_std_after.toFixed(1)}`} /><ImageCard title="4) Final PCA input" image={preview.final_preprocessed} subtitle={`PCA input · D=${preview.stats.vector_length}`} /></div><div className="grid gap-4 xl:grid-cols-2"><Panel><div className="mb-3 flex items-center justify-between"><div><h3 className="text-sm font-bold text-slate-900 dark:text-white">Before vs. after histogram</h3><p className="text-[11px] text-slate-400">Gray std {preview.stats.gray_std_before.toFixed(1)} → {preview.stats.gray_std_after.toFixed(1)}</p></div><FlaskConical size={17} className="text-cyan-500" /></div><div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={histData}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="value" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Bar dataKey="gray" name="Before" fill="#94a3b8" maxBarSize={3} /><Bar dataKey="equalized" name="After" fill="#22d3ee" maxBarSize={3} /></BarChart></ResponsiveContainer></div></Panel><Panel><div className="mb-3"><h3 className="text-sm font-bold text-slate-900 dark:text-white">Cumulative distribution function</h3><p className="text-[11px] text-slate-400">A flatter CDF indicates broader contrast usage.</p></div><div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={cdfData}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="value" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis domain={[0, 1]} tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Line dataKey="before" name="Before" stroke="#94a3b8" dot={false} /><Line dataKey="after" name="After" stroke="#a78bfa" dot={false} /><Line dataKey="ideal" name="Ideal" stroke="#a3e635" dot={false} strokeDasharray="5 5" /></LineChart></ResponsiveContainer></div></Panel></div><Panel><div className="mb-3 flex items-center gap-2"><Database size={16} className="text-cyan-500" /><h3 className="text-sm font-bold text-slate-900 dark:text-white">Vector statistics</h3></div><div className="grid grid-cols-2 gap-2 sm:grid-cols-5"><Stat label="Vector length D" value={String(preview.stats.vector_length)} /><Stat label="Mean" value={preview.stats.mean.toFixed(4)} /><Stat label="Std" value={preview.stats.std.toFixed(4)} /><Stat label="Min" value={preview.stats.min.toFixed(4)} /><Stat label="Max" value={preview.stats.max.toFixed(4)} /></div></Panel></> : <Panel className="grid min-h-[420px] place-items-center"><div className="text-center">{busy ? <LoaderCircle size={32} className="mx-auto animate-spin text-cyan-400" /> : <FileImage size={32} className="mx-auto text-slate-400" />}<p className="mt-3 text-sm font-bold text-slate-700 dark:text-slate-200">{busy ? "Building preprocessing pipeline…" : "Choose a dataset face or upload an image."}</p></div></Panel>}</main></div>;
}

function Range({ label, value, min, max, step, onChange }: { label: string; value: number; min: number; max: number; step: number; onChange: (value: number) => void }) {
  return <label className="mt-3 block text-[10px] font-bold text-slate-500"><span className="flex justify-between"><span>{label}</span><span className="font-mono text-cyan-600 dark:text-cyan-300">{value}</span></span><input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="mt-1 w-full accent-cyan-400" /></label>;
}

function SplitTab({ summary, split, setSplit, preview, busy, applyBusy, appliedNotice, hasCustomPipeline, onApply }: { summary: Phase2Summary | null; split: Phase2Split; setSplit: React.Dispatch<React.SetStateAction<Phase2Split>>; preview: Phase2SplitPreview | null; busy: boolean; applyBusy: boolean; appliedNotice: string | null; hasCustomPipeline: boolean; onApply: () => void }) {
  const counts = preview?.counts ?? summary?.counts;
  const knownIdentities = 50 - split.n_unknown;
  const chartData = counts ? [{ name: "Train", value: counts.train }, { name: "Known test", value: counts.known_test }, { name: "Unknown", value: counts.unknown_test }] : [];
  return <div className="space-y-4"><div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><Kpi label="Train" value={`${counts?.train ?? "—"} images`} detail={`${knownIdentities} known identities · ${split.n_train} each`} color="text-cyan-600 dark:text-cyan-300" /><Kpi label="Known test" value={`${counts?.known_test ?? "—"} images`} detail={`${knownIdentities} identities · ${15 - split.n_train} each`} color="text-orange-500" /><Kpi label="Unknown test" value={`${counts?.unknown_test ?? "—"} images`} detail={`${split.n_unknown} held-out identities · 15 each`} color="text-slate-500 dark:text-slate-300" /><Kpi label="Feature vector D" value={`${summary?.summary.train.vector_length ?? 6144}`} detail={`${summary?.prep.width ?? 64} × ${summary?.prep.height ?? 96} pixels`} color="text-violet-600 dark:text-violet-300" /></div><div className="grid gap-4 xl:grid-cols-[350px_minmax(0,1fr)]"><Panel><div className="mb-4 flex items-center justify-between"><div><h3 className="text-sm font-bold text-slate-900 dark:text-white">Split settings</h3><p className="mt-1 text-[10px] text-slate-400">Live preview only; canonical defaults stay untouched. Saving creates a temporary variant.</p></div><Split size={17} className="text-cyan-500" /></div><Range label="Unknown identities" value={split.n_unknown} min={0} max={25} step={1} onChange={(value) => setSplit((current) => ({ ...current, n_unknown: value }))} /><Range label="Train images / person" value={split.n_train} min={2} max={14} step={1} onChange={(value) => setSplit((current) => ({ ...current, n_train: value }))} /><Range label="Random seed" value={split.seed} min={0} max={50} step={1} onChange={(value) => setSplit((current) => ({ ...current, seed: value }))} /><label className="mt-4 block text-[10px] font-bold text-slate-500">Selection mode<select value={split.mode} onChange={(e) => setSplit((current) => ({ ...current, mode: e.target.value as "random" | "first n" }))} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-xs dark:border-slate-800 dark:bg-slate-950"><option value="random">Random</option><option value="first n">First n</option></select></label>{busy ? <p className="mt-4 flex items-center gap-2 text-[10px] text-cyan-500"><LoaderCircle size={13} className="animate-spin" /> Updating preview…</p> : null}{appliedNotice ? <p role="status" className="mt-3 rounded-xl bg-lime-50 p-3 text-[10px] text-lime-700 dark:bg-lime-400/10 dark:text-lime-300">{appliedNotice}</p> : null}<button type="button" onClick={onApply} disabled={applyBusy || busy || !hasCustomPipeline} className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 px-3 py-3 text-xs font-bold text-slate-950 disabled:cursor-not-allowed disabled:opacity-50">{applyBusy ? <LoaderCircle size={14} className="animate-spin" /> : <Save size={14} />}{applyBusy ? "Rebuilding Phase 2 and PCA…" : "Save temporary pipeline"}</button></Panel><Panel><div className="mb-3 flex items-center justify-between"><div><h3 className="text-sm font-bold text-slate-900 dark:text-white">50 × 15 split map</h3><p className="mt-1 text-[10px] text-slate-400">Hover a cell for subject, image, and role.</p></div><div className="flex gap-2 text-[9px] font-bold"><span className="text-cyan-600">■ Train</span><span className="text-orange-500">■ Test</span><span className="text-slate-400">■ Unknown</span></div></div>{preview ? <div className="overflow-x-auto"><div className="grid min-w-[640px] grid-cols-[42px_repeat(15,minmax(0,1fr))] gap-1">{Array.from({ length: 16 }, (_, column) => column === 0 ? <div key="corner" /> : <div key={`head-${column}`} className="text-center font-mono text-[8px] text-slate-400">{column}</div>)}{preview.role_matrix.map((row, subjectIndex) => <div key={`row-${subjectIndex}`} className="contents"><div className="flex items-center justify-end pr-1 font-mono text-[9px] text-slate-400">s{String(subjectIndex + 1).padStart(2, "0")}</div>{row.map((role, imgIndex) => <div key={`${subjectIndex}-${imgIndex}`} title={`Subject s${String(subjectIndex + 1).padStart(2, "0")}, image ${imgIndex + 1}: ${role === 1 ? "train" : role === 2 ? "known test" : "unknown"}`} className={`aspect-square rounded-sm ${role === 1 ? "bg-cyan-400" : role === 2 ? "bg-orange-400" : "bg-slate-300 dark:bg-slate-700"}`} />)}</div>)}</div></div> : <div className="grid h-48 place-items-center text-xs text-slate-400">Loading split map…</div>}<div className="mt-4 h-48"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData}><CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" /><XAxis dataKey="name" tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><YAxis tick={{ fontSize: 9, fill: "var(--chart-axis)" }} /><Tooltip /><Bar dataKey="value" fill="#22d3ee" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div></Panel></div><Panel><div className="mb-3 flex items-center gap-2"><Database size={16} className="text-cyan-500" /><h3 className="text-sm font-bold text-slate-900 dark:text-white">Preprocessed training gallery</h3></div><div className="grid gap-4 lg:grid-cols-[220px_minmax(0,1fr)]"><div><p className="mb-2 text-[10px] font-bold uppercase tracking-wider text-slate-400">Train mean face</p><div className="rounded-xl bg-slate-950 p-3"><img src={summary?.train_mean_face} alt="Train mean face" className="mx-auto max-h-64 object-contain" /></div></div><div className="grid grid-cols-4 gap-3 sm:grid-cols-8">{summary?.random_faces.map((image, index) => <div key={image} className="text-center"><img src={image} alt={summary.random_face_labels?.[index] || `Training sample ${index + 1}`} className="aspect-[2/3] w-full rounded-xl border border-slate-200 bg-slate-50 object-cover dark:border-slate-800 dark:bg-slate-950" /><p className="mt-1 font-mono text-[9px] text-slate-400">{summary.random_face_labels?.[index] || `sample ${index + 1}`}</p></div>)}</div></div></Panel></div>;
}
