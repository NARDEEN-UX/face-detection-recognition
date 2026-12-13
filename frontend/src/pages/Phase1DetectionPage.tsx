import { useEffect, useMemo, useRef, useState } from "react";
import { BarChart3, Beaker, ChevronLeft, ChevronRight, Database, FlaskConical, LoaderCircle, Play, RefreshCcw, Search, SlidersHorizontal, Sparkles, Upload, Video } from "lucide-react";
import { dataUriToFile, detectImage, getBenchmark, getSample, getSubject } from "../api/phase1Client";
import { BenchmarkCharts } from "../components/BenchmarkCharts";
import { DetectionCompare, methodLabel } from "../components/DetectionCompare";
import { GroundTruthContext } from "../context/phase1Context";
import { useStudioInput } from "../context/studioInputContext";
import { DropzoneUploader } from "../components/DropzoneUploader";
import { WebcamCapture } from "../components/WebcamCapture";
import type { BenchmarkResponse, Box, DatasetSummary, DetectionMethod, DetectionResponse, DetectionTuning, SubjectResponse } from "../types/phase1";

type Tab = "playground" | "dataset" | "benchmark" | "tuning";
const methods: Array<{ id: DetectionMethod; title: string; detail: string; recommended?: boolean }> = [
  { id: "haar_calibrated", title: "Haar calibrated", detail: "Recommended · label-aware geometry", recommended: true },
  { id: "haar_raw", title: "Haar raw", detail: "Square cascade baseline" },
  { id: "skin", title: "YCrCb skin", detail: "From-scratch segmentation" },
  { id: "auto", title: "Auto hybrid", detail: "Calibrated Haar + fallback" },
];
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

export function Phase1DetectionPage({ summary }: { summary: DatasetSummary | null }) {
  const { file, setFile } = useStudioInput();
  const [tab, setTab] = useState<Tab>("playground");
  const [method, setMethod] = useState<DetectionMethod>("haar_calibrated");
  const [simulateGrayscale, setSimulateGrayscale] = useState(false);
  const [includeDebug, setIncludeDebug] = useState(false);
  const [result, setResult] = useState<DetectionResponse | null>(null);
  const [comparison, setComparison] = useState<Array<{ method: DetectionMethod; result: DetectionResponse }>>([]);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [tuning, setTuning] = useState<DetectionTuning>({ cr_min: 133, cr_max: 173, cb_min: 77, cb_max: 127, y_min: 80, scale_factor: 1.1, min_neighbors: 5, ws: 0.9, hs: 1.4, dy: -0.05 });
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

  async function execute(nextMethod = method, nextTuning = tuning) {
    if (!file) { setToast("Choose an image first."); return null; }
    setBusy(true);
    try {
      const response = await detectImage(file, nextMethod, { simulateGrayscale, includeDebug: includeDebug || tab === "tuning", tuning: nextTuning });
      setResult(response);
      return response;
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Detection failed.");
      return null;
    } finally { setBusy(false); }
  }

  async function compareAll() {
    if (!file) { setToast("Choose an image before comparing methods."); return; }
    setBusy(true);
    try {
      const responses = await Promise.all(methods.map(async ({ id }) => ({ method: id, result: await detectImage(file, id, { simulateGrayscale, includeDebug: id === "skin" || id === "auto", tuning }) })));
      setComparison(responses);
      setResult(responses.find((item) => item.method === method)?.result || responses[0].result);
    } catch (error) { setToast(error instanceof Error ? error.message : "Comparison failed."); }
    finally { setBusy(false); }
  }

  useEffect(() => {
    if (!file || file === lastAutoRunFile.current || tab === "tuning") return;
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
      setTab("playground"); setResult(null); setComparison([]);
      setToast(`Loaded s${String(item.subject).padStart(2, "0")} / image ${String(item.img).padStart(2, "0")}`);
    } catch (error) { setToast(error instanceof Error ? error.message : "Could not load preset."); }
  }

  async function loadSubject() {
    setSubjectLoading(true);
    try { setSubjectData(await getSubject(subject, showPrediction, method)); }
    catch (error) { setToast(error instanceof Error ? error.message : "Could not load subject."); }
    finally { setSubjectLoading(false); }
  }
  useEffect(() => { if (tab === "dataset") void loadSubject(); }, [tab, subject, showPrediction, method]);

  async function openInPlayground(subjectId: number, imgNo: number) {
    await loadPreset({ subject: subjectId, img: imgNo });
  }

  useEffect(() => {
    if (tab !== "tuning" || !file) return;
    const timer = window.setTimeout(() => { void execute(method, tuning); }, 450);
    return () => window.clearTimeout(timer);
  }, [tuning, tab, file]);

  useEffect(() => {
    if (tab !== "benchmark" || benchmark || benchmarkLoading) return;
    setBenchmarkLoading(true);
    getBenchmark(false).then(setBenchmark).catch((error) => setToast(error instanceof Error ? error.message : "Benchmark unavailable.")).finally(() => setBenchmarkLoading(false));
  }, [tab, benchmark, benchmarkLoading]);

  function downloadCrop(data: string) {
    const anchor = document.createElement("a"); anchor.href = data; anchor.download = "detected-face.png"; anchor.click();
  }

  const activeLabel = methods.find((item) => item.id === method)?.title || method;
  return <GroundTruthContext.Provider value={groundTruth ? { box: groundTruth, cropUrl: officialCropUrl } : null}><div id="phase1-studio" className="mx-auto max-w-[1600px] p-5 md:p-8">
    <div className="mb-6 flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between"><div><div className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-300"><span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Phase 1 · live detection studio</div><h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Inspect. Compare. Calibrate.</h2><p className="mt-2 max-w-2xl text-sm text-slate-500 dark:text-slate-400">A hands-on visual lab for the Georgia Tech face detector. Every result stays close to the pixels and the measurement.</p></div><div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800 dark:bg-slate-900"><TabButton active={tab === "playground"} icon={Upload} label="Playground" onClick={() => setTab("playground")} /><TabButton active={tab === "dataset"} icon={Database} label="Dataset explorer" onClick={() => setTab("dataset")} /><TabButton active={tab === "benchmark"} icon={BarChart3} label="Benchmark" onClick={() => setTab("benchmark")} /><TabButton active={tab === "tuning"} icon={SlidersHorizontal} label="Tuning lab" onClick={() => setTab("tuning")} /></div></div>

    {tab === "playground" || tab === "tuning" ? <div className="grid gap-5 xl:grid-cols-[350px_minmax(0,1fr)]"><aside className="space-y-4"><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Input source</h3><span className="rounded-full bg-slate-100 px-2 py-1 text-[9px] font-bold text-slate-500 dark:bg-slate-800">RGB + grayscale</span></div><DropzoneUploader file={file} onFile={(next) => { setFile(next); setResult(null); setComparison([]); }} /><div className="my-3 grid grid-cols-2 gap-2"><WebcamCapture onCapture={(next) => { setFile(next); setResult(null); }} /><div className="rounded-2xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/50"><div className="flex h-full flex-col justify-between"><div><Video size={20} className="mb-2 text-violet-400" /><p className="text-xs font-bold text-slate-700 dark:text-slate-200">Fast presets</p><p className="mt-1 text-[10px] leading-relaxed text-slate-400">Hard cases from the labeled set.</p></div><div className="mt-3 space-y-1">{presets.slice(0, 2).map((preset) => <button key={preset.label} onClick={() => void loadPreset(preset)} className="block w-full truncate text-left text-[10px] font-semibold text-cyan-600 hover:text-cyan-400">{preset.label} ↗</button>)}</div></div></div></div></div><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center justify-between"><h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Detector</h3><span className="font-mono text-[10px] text-slate-400">{activeLabel}</span></div><div className="space-y-2">{methods.map((item) => <button key={item.id} onClick={() => setMethod(item.id)} className={`w-full rounded-xl border p-3 text-left transition ${method === item.id ? "border-cyan-300 bg-cyan-50 dark:border-cyan-400/30 dark:bg-cyan-400/10" : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"}`}><div className="flex items-center justify-between"><span className="text-xs font-bold text-slate-800 dark:text-slate-100">{item.title}</span>{item.recommended ? <span className="rounded-full bg-lime-100 px-1.5 py-0.5 text-[9px] font-bold text-lime-700 dark:bg-lime-400/10 dark:text-lime-300">Recommended</span> : null}</div><p className="mt-1 text-[10px] text-slate-400">{item.detail}</p></button>)}</div><div className="mt-4 space-y-3 border-t border-slate-100 pt-4 dark:border-slate-800"><Toggle checked={simulateGrayscale} onChange={setSimulateGrayscale} label="Simulate grayscale input" /><Toggle checked={includeDebug} onChange={setIncludeDebug} label="Show segmentation debug" /></div><div className="mt-4 grid grid-cols-2 gap-2"><button onClick={() => void execute()} disabled={busy || !file} className="flex items-center justify-center gap-2 rounded-xl bg-slate-950 px-3 py-3 text-xs font-bold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-cyan-400 dark:text-slate-950"><Play size={14} fill="currentColor" /> {busy ? "Running" : "Detect"}</button><button onClick={() => void compareAll()} disabled={busy || !file} className="flex items-center justify-center gap-2 rounded-xl border border-cyan-300 px-3 py-3 text-[11px] font-bold text-cyan-700 transition hover:bg-cyan-50 disabled:opacity-40 dark:border-cyan-400/30 dark:text-cyan-300"><Sparkles size={14} /> Compare all</button></div></div><div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="mb-3 flex items-center gap-2"><Search size={15} className="text-cyan-500" /><h3 className="text-xs font-bold text-slate-800 dark:text-white">Quick-pick hard cases</h3></div><div className="grid grid-cols-2 gap-2">{presets.map((preset) => <button key={preset.label} onClick={() => void loadPreset(preset)} className="rounded-xl border border-slate-200 px-2 py-2 text-left text-[10px] font-semibold text-slate-500 transition hover:border-cyan-300 hover:text-cyan-600 dark:border-slate-800 dark:text-slate-400">{preset.label}<span className="mt-1 block font-mono text-[9px] text-slate-400">s{String(preset.subject).padStart(2, "0")} / {preset.img}</span></button>)}</div></div></aside><main className="min-w-0"><DetectionCompare originalUrl={originalUrl} result={result} comparison={comparison} onDownload={downloadCrop} />{tab === "playground" ? <div className="mt-4 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><div className="flex items-center gap-2 text-xs font-bold text-slate-800 dark:text-white"><FlaskConical size={16} className="text-cyan-500" /> What this studio measures</div><div className="mt-3 grid gap-3 text-[11px] text-slate-500 sm:grid-cols-3 dark:text-slate-400"><p><strong className="text-slate-800 dark:text-slate-200">Found:</strong> did the detector produce a box?</p><p><strong className="text-slate-800 dark:text-slate-200">Geometry:</strong> does it match the label convention?</p><p><strong className="text-slate-800 dark:text-slate-200">Speed:</strong> how much time does each path spend?</p></div></div> : null}</main></div> : null}

    {tab === "tuning" ? <TuningPanel tuning={tuning} setTuning={setTuning} onReset={() => setTuning({ cr_min: 133, cr_max: 173, cb_min: 77, cb_max: 127, y_min: 80, scale_factor: 1.1, min_neighbors: 5, ws: 0.9, hs: 1.4, dy: -0.05 })} /> : null}
    {tab === "dataset" ? <DatasetPanel subject={subject} setSubject={setSubject} data={subjectData} loading={subjectLoading} showGroundTruth={showGroundTruth} setShowGroundTruth={setShowGroundTruth} showPrediction={showPrediction} setShowPrediction={setShowPrediction} compareOfficial={compareOfficial} setCompareOfficial={setCompareOfficial} onOpen={openInPlayground} onPrev={() => setSubject((value) => Math.max(1, value - 1))} onNext={() => setSubject((value) => Math.min(50, value + 1))} /> : null}
    {tab === "benchmark" ? <div>{benchmarkLoading ? <div className="grid place-items-center rounded-2xl border border-slate-200 bg-white py-24 dark:border-slate-800 dark:bg-slate-900"><LoaderCircle className="animate-spin text-cyan-400" size={28} /><p className="mt-3 text-xs text-slate-400">Loading cached benchmark…</p></div> : benchmark ? <><div className="mb-4 flex items-center justify-between"><p className="text-xs text-slate-400">Cached evaluation across the 750-image dataset.</p><button onClick={() => { setBenchmarkLoading(true); getBenchmark(true).then(setBenchmark).catch((error) => setToast(error instanceof Error ? error.message : "Benchmark failed.")).finally(() => setBenchmarkLoading(false)); }} className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-bold text-slate-600 transition hover:border-cyan-300 hover:text-cyan-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"><RefreshCcw size={14} /> Re-run 750 images</button></div><BenchmarkCharts benchmark={benchmark} onInspect={(subjectId, imgNo) => void openInPlayground(subjectId, imgNo)} /></> : null}</div> : null}
    {toast ? <div className="fixed bottom-6 right-6 z-50 max-w-sm rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs font-semibold text-slate-800 shadow-2xl dark:border-slate-700 dark:bg-slate-950 dark:text-white">{toast}</div> : null}
  </div></GroundTruthContext.Provider>;
}

function TuningPanel({ tuning, setTuning, onReset }: { tuning: DetectionTuning; setTuning: React.Dispatch<React.SetStateAction<DetectionTuning>>; onReset: () => void }) {
  const fields: Array<{ key: keyof DetectionTuning; label: string; min: number; max: number; step: number }> = [
    { key: "cr_min", label: "Cr minimum", min: 100, max: 180, step: 1 }, { key: "cr_max", label: "Cr maximum", min: 140, max: 210, step: 1 }, { key: "cb_min", label: "Cb minimum", min: 50, max: 140, step: 1 }, { key: "cb_max", label: "Cb maximum", min: 90, max: 180, step: 1 }, { key: "y_min", label: "Brightness Y", min: 0, max: 200, step: 5 }, { key: "scale_factor", label: "Haar scale factor", min: 1.02, max: 1.5, step: 0.01 }, { key: "min_neighbors", label: "Haar min neighbors", min: 1, max: 12, step: 1 }, { key: "ws", label: "Width scale (WS)", min: 0.5, max: 1.3, step: 0.05 }, { key: "hs", label: "Height stretch (HS)", min: 0.8, max: 2.2, step: 0.05 }, { key: "dy", label: "Vertical shift (DY)", min: -0.3, max: 0.3, step: 0.01 },
  ];
  return <section className="mt-5 rounded-2xl border border-cyan-200 bg-cyan-50/60 p-5 dark:border-cyan-400/20 dark:bg-cyan-400/5"><div className="mb-4 flex flex-wrap items-center justify-between gap-3"><div><div className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white"><SlidersHorizontal size={17} className="text-cyan-500" /> Interactive parameter lab</div><p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">Changes auto-apply to the active image after a short debounce.</p></div><button onClick={onReset} className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-[11px] font-bold text-slate-600 transition hover:border-cyan-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300">Reset calibrated defaults</button></div><div className="grid gap-x-6 gap-y-4 md:grid-cols-2 xl:grid-cols-5">{fields.map((field) => <label key={field.key} className="block"><div className="mb-1 flex justify-between gap-3 text-[10px] font-bold text-slate-600 dark:text-slate-300"><span>{field.label}</span><span className="font-mono text-cyan-600 dark:text-cyan-300">{tuning[field.key]}</span></div><input type="range" min={field.min} max={field.max} step={field.step} value={tuning[field.key] ?? field.min} onChange={(event) => setTuning((current) => ({ ...current, [field.key]: Number(event.target.value) }))} className="w-full accent-cyan-400" /></label>)}</div></section>;
}

function DatasetPanel({ subject, setSubject, data, loading, showGroundTruth, setShowGroundTruth, showPrediction, setShowPrediction, compareOfficial, setCompareOfficial, onOpen, onPrev, onNext }: { subject: number; setSubject: (value: number) => void; data: SubjectResponse | null; loading: boolean; showGroundTruth: boolean; setShowGroundTruth: (value: boolean) => void; showPrediction: boolean; setShowPrediction: (value: boolean) => void; compareOfficial: boolean; setCompareOfficial: (value: boolean) => void; onOpen: (subject: number, imgNo: number) => void; onPrev: () => void; onNext: () => void }) {
  return <div className="space-y-4 animate-slide-up"><div className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 md:flex-row md:items-center md:justify-between"><div><p className="text-[10px] font-bold uppercase tracking-widest text-cyan-600 dark:text-cyan-300">Dataset explorer</p><h2 className="mt-1 text-xl font-black text-slate-950 dark:text-white">Subject s{String(subject).padStart(2, "0")} <span className="text-slate-400">/ 15 poses</span></h2></div><div className="flex flex-wrap items-center gap-2"><button onClick={onPrev} disabled={subject === 1} className="grid h-9 w-9 place-items-center rounded-xl border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronLeft size={16} /></button><select value={subject} onChange={(event) => setSubject(Number(event.target.value))} className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-bold text-slate-700 outline-none dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200">{Array.from({ length: 50 }, (_, index) => index + 1).map((id) => <option key={id} value={id}>s{String(id).padStart(2, "0")}</option>)}</select><button onClick={onNext} disabled={subject === 50} className="grid h-9 w-9 place-items-center rounded-xl border border-slate-200 text-slate-500 disabled:opacity-30 dark:border-slate-800"><ChevronRight size={16} /></button></div></div><div className="flex flex-wrap gap-4 rounded-2xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900"><Toggle checked={showGroundTruth} onChange={setShowGroundTruth} label="Show ground truth" /><Toggle checked={showPrediction} onChange={setShowPrediction} label="Show prediction + IoU" /><Toggle checked={compareOfficial} onChange={setCompareOfficial} label="Compare official crop" /><span className="ml-auto hidden text-[10px] text-slate-400 md:block">Green = GT · red = detector</span></div>{loading ? <div className="grid place-items-center rounded-2xl border border-slate-200 bg-white py-24 dark:border-slate-800 dark:bg-slate-900"><LoaderCircle className="animate-spin text-cyan-400" size={27} /></div> : <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">{data?.images.map((item) => <button key={item.img_no} onClick={() => onOpen(item.subject, item.img_no)} className="group overflow-hidden rounded-2xl border border-slate-200 bg-white text-left transition hover:-translate-y-1 hover:border-cyan-300 hover:shadow-glow dark:border-slate-800 dark:bg-slate-900"><div className="relative aspect-[4/3] bg-slate-100 dark:bg-slate-950"><img src={(showPrediction && item.annotated_image_base64) || item.thumbnail_base64} alt={`Subject ${item.subject} image ${item.img_no}`} className="h-full w-full object-contain" />{showGroundTruth ? <span className="absolute left-2 top-2 rounded-full bg-lime-400 px-1.5 py-1 text-[9px] font-black text-slate-950">GT</span> : null}{item.detection ? <span className={`absolute right-2 top-2 rounded-full px-1.5 py-1 text-[9px] font-black ${item.detection.iou >= 0.5 ? "bg-lime-400 text-slate-950" : "bg-rose-400 text-white"}`}>IoU {item.detection.iou.toFixed(2)}</span> : null}</div><div className="p-3"><div className="flex items-center justify-between"><span className="text-xs font-bold text-slate-800 dark:text-white">Image {String(item.img_no).padStart(2, "0")}</span><span className="font-mono text-[9px] text-slate-400">lab{String(item.lab_no).padStart(3, "0")}</span></div>{compareOfficial && item.official_crop_base64 ? <div className="mt-3 flex items-center gap-2"><img src={item.official_crop_base64} alt="Official crop" className="h-10 w-10 rounded-lg object-cover" /><span className="text-[10px] text-slate-400">Official crop<br /><span className="text-cyan-500">Open in playground →</span></span></div> : <p className="mt-2 text-[10px] text-slate-400">GT {item.gt_box.width} × {item.gt_box.height}px · inspect →</p>}</div></button>)}</div>}</div>;
}
