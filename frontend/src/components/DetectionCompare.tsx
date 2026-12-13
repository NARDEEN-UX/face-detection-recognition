import { Download, Image as ImageIcon, Maximize2, ScanFace, X } from "lucide-react";
import { useState } from "react";
import { useGroundTruth } from "../context/phase1Context";
import type { Box, DetectionResponse } from "../types/phase1";

function Metric({ label, value, accent = "text-slate-800 dark:text-white" }: { label: string; value: string; accent?: string }) {
  return <div className="rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-800 dark:bg-slate-900"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className={`mt-1 truncate text-xs font-bold ${accent}`}>{value}</p></div>;
}

function ImagePanel({ title, src, alt, onInspect }: { title: string; src?: string | null; alt: string; onInspect?: () => void }) {
  return <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
    <div className="flex items-center justify-between border-b border-slate-200 px-3 py-2 dark:border-slate-800"><span className="text-[10px] font-bold uppercase tracking-[0.16em] text-slate-500">{title}</span>{src && onInspect ? <button onClick={onInspect} className="text-slate-400 transition hover:text-cyan-400" aria-label={`Inspect ${title}`}><Maximize2 size={14} /></button> : null}</div>
    <div className="flex min-h-[180px] items-center justify-center p-2"><>{src ? <img src={src} alt={alt} className="max-h-[270px] w-full rounded-xl object-contain" /> : <div className="py-12 text-center text-xs text-slate-400"><ImageIcon size={22} className="mx-auto mb-2 opacity-50" />Waiting for a result</div>}</></div>
  </div>;
}

export function DetectionResultPanel({ originalUrl, result, groundTruth = null, onDownload }: { originalUrl: string | null; result: DetectionResponse | null; groundTruth?: Box | null; onDownload: (data: string) => void }) {
  const [inspect, setInspect] = useState<string | null>(null);
  const datasetReference = useGroundTruth();
  groundTruth = groundTruth || datasetReference?.box || null;
  const display = result;
  const source = inspect || display?.annotated_image_base64 || originalUrl;
  const iou = display?.box && groundTruth ? calculateIoU(display.box, groundTruth) : null;
  return <div className="space-y-4 animate-slide-up">
    <div className="grid gap-3 md:grid-cols-3">
      <ImagePanel title="Original input" src={originalUrl} alt="Original input" onInspect={() => originalUrl && setInspect(originalUrl)} />
      <ImagePanel title="Annotated detection" src={display?.annotated_image_base64} alt="Annotated face detection" onInspect={() => display?.annotated_image_base64 && setInspect(display.annotated_image_base64)} />
      <ImagePanel title="Extracted face crop" src={display?.cropped_face_base64} alt="Extracted face crop" onInspect={() => display?.cropped_face_base64 && setInspect(display.cropped_face_base64)} />
    </div>
    {display ? <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Metric label="Status" value={display.found ? "Face found" : "No face found"} accent={display.found ? "text-lime-600 dark:text-lime-300" : "text-rose-500"} />
      <Metric label="Method used" value="Auto Hybrid" />
      <Metric label="Color mode" value={display.is_grayscale ? "Grayscale" : "RGB color"} />
      <Metric label="Inference" value={`${display.inference_ms.toFixed(1)} ms`} accent="text-cyan-600 dark:text-cyan-300" />
      {display.box ? <Metric label="Box" value={`(${display.box.x1}, ${display.box.y1}) → (${display.box.x2}, ${display.box.y2})`} /> : null}
      {display.box ? <Metric label="Dimensions" value={`${display.box.width} × ${display.box.height}px`} /> : null}
      {groundTruth ? <Metric label="Dataset ground truth" value={`${groundTruth.width} × ${groundTruth.height}px`} accent="text-lime-600 dark:text-lime-300" /> : null}
      {iou !== null ? <Metric label="Dataset IoU" value={iou.toFixed(2)} accent={iou >= 0.5 ? "text-lime-600 dark:text-lime-300" : "text-rose-500"} /> : null}
    </div> : <div className="rounded-2xl border border-dashed border-slate-300 p-8 text-center text-sm text-slate-400 dark:border-slate-700"><ScanFace size={24} className="mx-auto mb-2 text-cyan-400" />Run a detector to populate the inspection board.</div>}
    {display?.cropped_face_base64 ? <button onClick={() => onDownload(display.cropped_face_base64!)} className="flex items-center gap-2 rounded-xl border border-cyan-300 bg-cyan-50 px-3 py-2 text-xs font-bold text-cyan-700 transition hover:bg-cyan-100 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300"><Download size={14} /> Download crop PNG</button> : null}
    {datasetReference?.cropUrl ? <div className="rounded-2xl border border-lime-200 bg-lime-50/70 p-4 dark:border-lime-400/20 dark:bg-lime-400/5"><div className="mb-3 flex items-center justify-between"><div><h3 className="text-sm font-bold text-slate-900 dark:text-white">Dataset reference crop</h3><p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">Official crop from the selected labeled sample. It remains available when a detector misses.</p></div><span className="rounded-full bg-lime-400 px-2 py-1 text-[10px] font-black text-slate-950">Ground truth</span></div><img src={datasetReference.cropUrl} alt="Official dataset face crop" className="max-h-48 rounded-xl object-contain" /></div> : null}
    {inspect ? <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-6 backdrop-blur-sm" onClick={() => setInspect(null)}><button className="absolute right-6 top-6 grid h-10 w-10 place-items-center rounded-full bg-white/10 text-white" aria-label="Close inspection"><X size={20} /></button><img src={inspect} alt="Detailed inspection" className="max-h-[90vh] max-w-[92vw] rounded-2xl object-contain shadow-2xl" /></div> : null}
  </div>;
}

function calculateIoU(a: Box, b: Box): number {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}
