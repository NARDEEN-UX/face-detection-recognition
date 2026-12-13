import { useEffect, useMemo, useRef, useState } from "react";
import { BarChart3, ChevronLeft, ChevronRight, Database, FlaskConical, LoaderCircle, Play, RefreshCcw, Search, Upload, Video } from "lucide-react";
import { dataUriToFile, detectImage, getBenchmark, getSample, getSubject } from "../api/phase1Client";
import { BenchmarkCharts } from "../components/BenchmarkCharts";
import { DetectionResultPanel } from "../components/DetectionCompare";
import { GroundTruthContext } from "../context/phase1Context";
import { useStudioInput } from "../context/studioInputContext";
import { DropzoneUploader } from "../components/DropzoneUploader";
import { WebcamCapture } from "../components/WebcamCapture";
import type { BenchmarkResponse, Box, DatasetSummary, DetectionResponse, SubjectResponse } from "../types/phase1";

type Tab = "playground" | "dataset" | "benchmark";
const presets = [
  { label: "Clean frontal", subject: 1, img: 1 },
  { label: "Tilted head", subject: 6, img: 5 },
  { label: "Shelf clutter", subject: 5, img: 13 },
  { label: "Cap & shadow", subject: 32, img: 5 },
];

function TabButton({ active, icon: Icon, label, onClick }: { active: boolean; icon: typeof Upload; label: string; onClick: () => void }) {
  return <button onClick={onClick} className={`flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-bold transition ${active ? "bg-cyan-100 text-cyan-950 shadow-sm dark:bg-cyan-400 dark:text-slate-950" : "text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"}`}><Icon size={15} />{label}</button>;
}

function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (value: boolean) => void; label: string }) {
  return <button onClick={() => onChange(!checked)} className="flex items-center gap-2 text-left text-xs font-semibold text-slate-600 dark:text-slate-300"><span className={`relative h-5 w-9 rounded-full transition ${checked ? "bg-cyan-400" : "bg-slate-300 dark:bg-slate-700"}`}><span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition ${checked ? "left-[18px]" : "left-0.5"}`} /></span>{label}</button>;
}

export function Phase1DetectionPage({ summary, backendOnline }: { summary: DatasetSummary | null; backendOnline: boolean }) {
  const { file, setFile } = useStudioInput();
  const [tab, setTab] = useState<Tab>("playground");
  const [simulateGrayscale, setSimulateGrayscale] = useState(false);
  const [result, setResult] = useState<DetectionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [subject, setSubject] = useState(1);
  const [subjectData, setSubjectData] = useState<SubjectResponse | null>(null);
  const [subjectLoading, setSubjectLoading] = useState(false);
  const [showGroundTruth, setShowGroundTruth] = useState(true);
  const [showPrediction, setShowPrediction] = useState(false);
  const [compareOfficial, setCompareOfficial] = useState(false);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [groundTruth, setGroundTruth] = useState<Box | null>(null);
  const [officialCropUrl, setOfficialCropUrl] = useState<string | null>(null);
  const lastAutoRunFile = useRef<File | null>(null);

  const originalUrl = useMemo(() => file ? URL.createObjectURL(file) : null, [file]);
  useEffect(() => () => { if (originalUrl) URL.revokeObjectURL(originalUrl); }, [originalUrl]);
  useEffect(() => { if (!toast) return; const timer = window.setTimeout(() => setToast(null), 3500); return () => window.clearTimeout(timer); }, [toast]);

  async function execute() {
    if (!file) { setToast("Choose an image first."); return null; }
    setBusy(true);
    try {
      const response = await detectImage(file, { simulateGrayscale });
      setResult(response);
      return response;
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Detection failed.");
      return null;
    } finally { setBusy(false); }
  }

  useEffect(() => {
    if (!file || file === lastAutoRunFile.current) return;
    lastAutoRunFile.current = file;
    if (!/^s\d{2}_\d{2}\./i.test(file.name)) {
      setGroundTruth(null);
      setOfficialCropUrl(null);
    }
    const timer = window.setTimeout(() => { void execute(); }, 120);
    return () => window.clearTimeout(timer);
  }, [file, tab]);

  async function loadPreset(item: { subject: number; img: number; label?: string }) {
    try {
      const sample = await getSample(item.subject, item.img);
      setFile(dataUriToFile(sample.image_base64, `s${String(item.subject).padStart(2, "0")}_${String(item.img).padStart(2, "0")}.jpg`));
      setGroundTruth(sample.gt_box);
      setOfficialCropUrl(sample.official_crop_base64 || null);
      setTab("playground"); setResult(null);
      setToast(`Loaded s${String(item.subject).padStart(2, "0")} / image ${String(item.img).padStart(2, "0")}`);
    } catch (error) { setToast(error instanceof Error ? error.message : "Could not load preset."); }
  }

  async function loadSubject() {
    setSubjectLoading(true);
    try { setSubjectData(await getSubject(subject, showPrediction)); }
    catch (error) { setToast(error instanceof Error ? error.message : "Could not load subject."); }
    finally { setSubjectLoading(false); }
  }
  useEffect(() => { if (tab === "dataset") void loadSubject(); }, [tab, subject, showPrediction]);

  async function openInPlayground(subjectId: number, imgNo: number) {
    await loadPreset({ subject: subjectId, img: imgNo });
  }

  useEffect(() => {
    if (tab !== "benchmark" || benchmark) return;
    if (!backendOnline) {
      setBenchmarkLoading(false);
      return;
    }
    if (benchmarkLoading) return;
    setBenchmarkLoading(true);
    getBenchmark(false).then(setBenchmark).catch((error) => setToast(error instanceof Error ? error.message : "Benchmark unavailable.")).finally(() => setBenchmarkLoading(false));
  }, [tab, benchmark, benchmarkLoading, backendOnline]);

  function downloadCrop(data: string) {
    const anchor = document.createElement("a"); anchor.href = data; anchor.download = "detected-face.png"; anchor.click();
  }

  return <GroundTruthContext.Provider value={groundTruth ? { box: groundTruth, cropUrl: officialCropUrl } : null}><div id="phase1-studio" className="mx-auto max-w-[1600px] p-5 md:p-8">
    <div className="mb-6 flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between"><div><div className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-300"><span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Phase 1 · Auto Hybrid detection</div><h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Detect a face.</h2><p className="mt-2 max-w-2xl text-sm text-slate-500 dark:text-slate-400">This studio explores Auto Hybrid detection and its dataset results. Choose among detection methods in the Recognition + Detection studio.</p></div><div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800 dark:bg-slate-900"><TabButton active={tab === "playground"} icon={Upload} label="Playground" onClick={() => setTab("playground")} /><TabButton active={tab === "dataset"} icon={Database} label="Dataset explorer" onClick={() => setTab("dataset")} /><TabButton active={tab === "benchmark"} icon={BarChart3} label="Auto Hybrid metrics" onClick={() => setTab("benchmark")} /></div></div>

    {tab === "playground" ? <div className="grid gap-5 xl:grid-cols-[350px_minmax(0,1fr)]"><aside className="space-y-4"><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Input source</h3><span className="rounded-full bg-slate-100 px-2 py-1 text-[9px] font-bold text-slate-500 dark:bg-slate-800">RGB + grayscale</span></div><DropzoneUploader file={file} onFile={(next) => { setFile(next); setResult(null); }} /><div className="my-3 grid grid-cols-2 gap-2"><WebcamCapture onCapture={(next) => { setFile(next); setResult(null); }} /><div className="rounded-2xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/50"><div className="flex h-full flex-col justify-between"><div><Video size={20} className="mb-2 text-violet-400" /><p className="text-xs font-bold text-slate-700 dark:text-slate-200">Fast presets</p><p className="mt-1 text-[10px] leading-relaxed text-slate-400">Hard cases from the labeled set.</p></div><div className="mt-3 space-y-1">{presets.slice(0, 2).map((preset) => <button key={preset.label} onClick={() => void loadPreset(preset)} className="block w-full truncate text-left text-[10px] font-semibold text-cyan-600 hover:text-cyan-400">{preset.label} ↗</button>)}</div></div></div></div></div><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Detection method</h3><span className="rounded-full bg-lime-100 px-2 py-1 text-[9px] font-bold text-lime-700 dark:bg-lime-400/10 dark:text-lime-300">Auto Hybrid</span></div><p className="text-[11px] text-slate-500 dark:text-slate-400">One automatic detector handles color and grayscale inputs and returns a single face box.</p><div className="mt-4 border-t border-slate-100 pt-4 dark:border-slate-800"><Toggle checked={simulateGrayscale} onChange={setSimulateGrayscale} label="Simulate grayscale input" /></div><button onClick={() => void execute()} disabled={busy || !file} className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-slate-950 px-3 py-3 text-xs font-bold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-cyan-400 dark:text-slate-950"><Play size={14} fill="currentColor" /> {busy ? "Running Auto Hybrid…" : "Detect face"}</button></div><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center gap-2"><Search size={15} className="text-cyan-500" /><h3 className="text-xs font-bold text-slate-800 dark:text-white">Quick-pick hard cases</h3></div><div className="grid grid-cols-2 gap-2">{presets.map((preset) => <button key={preset.label} onClick={() => void loadPreset(preset)} className="rounded-xl border border-slate-200 px-2 py-2 text-left text-[10px] font-semibold text-slate-500 transition hover:border-cyan-300 hover:text-cyan-600 dark:border-slate-800 dark:text-slate-400">{preset.label}<span className="mt-1 block font-mono text-[9px] text-slate-400">s{String(preset.subject).padStart(2, "0")} / {preset.img}</span></button>)}</div></div></aside><main className="min-w-0"><DetectionResultPanel originalUrl={originalUrl} result={result} onDownload={downloadCrop} /><div className="mt-4 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="flex items-center gap-2 text-xs font-bold text-slate-800 dark:text-white"><FlaskConical size={16} className="text-cyan-500" /> What this studio measures</div><div className="mt-3 grid gap-3 text-[11px] text-slate-500 sm:grid-cols-3 dark:text-slate-400"><p><strong className="text-slate-800 dark:text-slate-200">Found:</strong> did Auto Hybrid produce a face box?</p><p><strong className="text-slate-800 dark:text-slate-200">Geometry:</strong> does it match the label convention?</p><p><strong className="text-slate-800 dark:text-slate-200">Speed:</strong> how long did detection take?</p></div></div></main></div> : null}

    {tab === "dataset" ? <DatasetPanel subject={subject} setSubject={setSubject} data={subjectData} loading={subjectLoading} showGroundTruth={showGroundTruth} setShowGroundTruth={setShowGroundTruth} showPrediction={showPrediction} setShowPrediction={setShowPrediction} compareOfficial={compareOfficial} setCompareOfficial={setCompareOfficial} onOpen={openInPlayground} onPrev={() => setSubject((value) => Math.max(1, value - 1))} onNext={() => setSubject((value) => Math.min(50, value + 1))} /> : null}
    {tab === "benchmark" ? <div>{!backendOnline ? <div className="grid min-h-64 place-items-center rounded-2xl border border-amber-200 bg-amber-50 p-8 text-center text-xs text-amber-800 dark:border-amber-400/20 dark:bg-amber-400/5 dark:text-amber-200"><div><strong>Backend offline.</strong><p className="mt-2">Start FastAPI to load the cached benchmark.</p></div></div> : benchmarkLoading ? <div className="grid place-items-center rounded-2xl border border-slate-200 bg-white py-24 dark:border-slate-800 dark:bg-slate-900"><LoaderCircle className="animate-spin text-cyan-400" size={28} /><p className="mt-3 text-xs text-slate-400">Loading cached benchmark…</p></div> : benchmark ? <><div className="mb-4 flex items-center justify-between"><p className="text-xs text-slate-400">Cached evaluation across the 750-image dataset.</p><button onClick={() => { setBenchmarkLoading(true); getBenchmark(true).then(setBenchmark).catch((error) => setToast(error instanceof Error ? error.message : "Benchmark failed.")).finally(() => setBenchmarkLoading(false)); }} className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-bold text-slate-600 transition hover:border-cyan-300 hover:text-cyan-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"><RefreshCcw size={14} /> Re-run 750 images</button></div><BenchmarkCharts benchmark={benchmark} onInspect={(subjectId, imgNo) => void openInPlayground(subjectId, imgNo)} /></> : null}</div> : null}
    {toast ? <div className="fixed bottom-6 right-6 z-50 max-w-sm rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs font-semibold text-slate-800 shadow-2xl dark:border-slate-700 dark:bg-slate-950 dark:text-white">{toast}</div> : null}
  </div></GroundTruthContext.Provider>;
}

function DatasetPanel({ subject, setSubject, data, loading, showGroundTruth, setShowGroundTruth, showPrediction, setShowPrediction, compareOfficial, setCompareOfficial, onOpen, onPrev, onNext }: { subject: number; setSubject: (value: number) => void; data: SubjectResponse | null; loading: boolean; showGroundTruth: boolean; setShowGroundTruth: (value: boolean) => void; showPrediction: boolean; setShowPrediction: (value: boolean) => void; compareOfficial: boolean; setCompareOfficial: (value: boolean) => void; onOpen: (subject: number, imgNo: number) => void; onPrev: () => void; onNext: () => void }) {
  return <div className="space-y-4 animate-slide-up"><div className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 md:flex-row md:items-center md:justify-between"><div><p className="text-[10px] font-bold uppercase tracking-widest text-cyan-600 dark:text-cyan-300">Dataset explorer</p><h2 className="mt-1 text-xl font-black text-slate-950 dark:text-white">Subject s{String(subject).padStart(2, "0")} <span className="text-slate-400">/ 15 poses</span></h2></div><div className="flex flex-wrap items-center gap-2"><button onClick={onPrev} disabled={subject === 1} className="grid h-9 w-9 place-items-center rounded-xl border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronLeft size={16} /></button><select value={subject} onChange={(event) => setSubject(Number(event.target.value))} className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-bold text-slate-700 outline-none dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200">{Array.from({ length: 50 }, (_, index) => index + 1).map((id) => <option key={id} value={id}>s{String(id).padStart(2, "0")}</option>)}</select><button onClick={onNext} disabled={subject === 50} className="grid h-9 w-9 place-items-center rounded-xl border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronRight size={16} /></button></div></div><div className="flex flex-wrap gap-4 rounded-2xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900"><Toggle checked={showGroundTruth} onChange={setShowGroundTruth} label="Show ground truth" /><Toggle checked={showPrediction} onChange={setShowPrediction} label="Show prediction + IoU" /><Toggle checked={compareOfficial} onChange={setCompareOfficial} label="Compare official crop" /><span className="ml-auto hidden text-[10px] text-slate-400 md:block">Green = GT · red = detector</span></div>{loading ? <div className="grid place-items-center rounded-2xl border border-slate-200 bg-white py-24 dark:border-slate-800 dark:bg-slate-900"><LoaderCircle className="animate-spin text-cyan-400" size={27} /></div> : <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">{data?.images.map((item) => <button key={item.img_no} onClick={() => onOpen(item.subject, item.img_no)} className="group overflow-hidden rounded-2xl border border-slate-200 bg-white text-left transition hover:-translate-y-1 hover:border-cyan-300 hover:shadow-glow dark:border-slate-800 dark:bg-slate-900"><div className="relative aspect-[4/3] bg-slate-100 dark:bg-slate-950"><img src={(showPrediction && item.annotated_image_base64) || item.thumbnail_base64} alt={`Subject ${item.subject} image ${item.img_no}`} className="h-full w-full object-contain" />{showGroundTruth ? <span className="absolute left-2 top-2 rounded-full bg-lime-400 px-1.5 py-1 text-[9px] font-black text-slate-950">GT</span> : null}{item.detection ? <span className={`absolute right-2 top-2 rounded-full px-1.5 py-1 text-[9px] font-black ${item.detection.iou >= 0.5 ? "bg-lime-400 text-slate-950" : "bg-rose-400 text-white"}`}>IoU {item.detection.iou.toFixed(2)}</span> : null}</div><div className="p-3"><div className="flex items-center justify-between"><span className="text-xs font-bold text-slate-800 dark:text-white">Image {String(item.img_no).padStart(2, "0")}</span><span className="font-mono text-[9px] text-slate-400">lab{String(item.lab_no).padStart(3, "0")}</span></div>{compareOfficial && item.official_crop_base64 ? <div className="mt-3 flex items-center gap-2"><img src={item.official_crop_base64} alt="Official crop" className="h-10 w-10 rounded-lg object-cover" /><span className="text-[10px] text-slate-400">Official crop<br /><span className="text-cyan-500">Open in playground →</span></span></div> : <p className="mt-2 text-[10px] text-slate-400">GT {item.gt_box.width} × {item.gt_box.height}px · inspect →</p>}</div></button>)}</div>}</div>;
}
