import { useEffect, useRef, useState } from "react";
import { FileImage, UploadCloud } from "lucide-react";

const accepted = "image/jpeg,image/png,image/bmp,image/gif,image/webp";

export function DropzoneUploader({ file, onFile }: { file: File | null; onFile: (file: File) => void }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div
      onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => { event.preventDefault(); setDragging(false); const dropped = event.dataTransfer.files[0]; if (dropped) onFile(dropped); }}
      onClick={() => inputRef.current?.click()}
      className={`group relative cursor-pointer overflow-hidden rounded-2xl border border-dashed p-4 transition ${dragging ? "border-cyan-400 bg-cyan-50 dark:bg-cyan-400/10" : "border-slate-300 bg-slate-50/70 hover:border-cyan-300 hover:bg-cyan-50/50 dark:border-slate-700 dark:bg-slate-900/50 dark:hover:bg-cyan-400/5"}`}
    >
      <input ref={inputRef} type="file" accept={accepted} className="hidden" onChange={(event) => { const selected = event.target.files?.[0]; if (selected) onFile(selected); }} />
      {preview ? (
        <div className="relative aspect-[16/9] overflow-hidden rounded-xl bg-slate-200 dark:bg-slate-950">
          <img src={preview} alt="Selected upload" className="h-full w-full object-contain" />
          <div className="absolute inset-x-2 bottom-2 flex items-center gap-2 rounded-lg bg-slate-950/75 px-3 py-2 text-[11px] text-white backdrop-blur"><FileImage size={14} className="text-cyan-300" /><span className="truncate">{file?.name}</span><span className="ml-auto text-slate-300">Replace</span></div>
        </div>
      ) : (
        <div className="flex aspect-[16/9] flex-col items-center justify-center text-center">
          <div className="mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-white text-cyan-500 shadow-sm dark:bg-slate-800"><UploadCloud size={23} /></div>
          <p className="text-sm font-bold text-slate-800 dark:text-white">Drop an image here</p>
          <p className="mt-1 text-xs text-slate-400">or click to browse · JPG, PNG, BMP, GIF</p>
        </div>
      )}
    </div>
  );
}
