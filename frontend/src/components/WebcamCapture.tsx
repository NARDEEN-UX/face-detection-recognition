import { useEffect, useRef, useState } from "react";
import { Camera, CircleStop, LoaderCircle, ScanLine } from "lucide-react";

export function WebcamCapture({ onCapture }: { onCapture: (file: File) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [active, setActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => () => streamRef.current?.getTracks().forEach((track) => track.stop()), []);

  async function startCamera() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      setActive(true);
    } catch {
      setError("Camera access was blocked. Check browser permissions and try again.");
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setActive(false);
  }

  async function snapshot() {
    if (!videoRef.current) return;
    setBusy(true);
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    canvas.getContext("2d")?.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    if (blob) onCapture(new File([blob], "webcam-capture.png", { type: "image/png" }));
    setBusy(false);
  }

  return (
    <div className="rounded-2xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/50">
      <div className="relative aspect-[16/9] overflow-hidden rounded-xl bg-slate-200 dark:bg-slate-950">
        <video ref={videoRef} autoPlay muted playsInline className={`h-full w-full object-cover ${active ? "" : "hidden"}`} />
        {!active ? <div className="flex h-full flex-col items-center justify-center text-center text-slate-500"><Camera size={25} className="mb-2 text-cyan-500 dark:text-cyan-400" /><p className="text-xs font-semibold text-slate-700 dark:text-slate-300">Camera ready</p><p className="mt-1 text-[10px] text-slate-500">No frame leaves your browser until you capture it.</p></div> : null}
        {active ? <div className="pointer-events-none absolute inset-5 rounded-xl border border-cyan-300/60"><ScanLine className="absolute -right-2 -top-2 text-cyan-300" size={16} /></div> : null}
      </div>
      <div className="mt-3 flex gap-2">
        {!active ? <button onClick={startCamera} className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-3 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300"><Camera size={15} /> Open camera</button> : <><button onClick={snapshot} disabled={busy} className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-3 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60">{busy ? <LoaderCircle size={15} className="animate-spin" /> : <ScanLine size={15} />} Capture & use</button><button onClick={stopCamera} className="grid w-11 place-items-center rounded-xl border border-slate-300 text-slate-500 transition hover:border-rose-400 hover:text-rose-500 dark:border-slate-700 dark:text-slate-400 dark:hover:text-rose-300"><CircleStop size={16} /></button></>}
      </div>
      {error ? <p className="mt-2 text-[11px] text-rose-500">{error}</p> : null}
    </div>
  );
}
