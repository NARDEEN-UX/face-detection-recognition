import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  CircleHelp,
  LoaderCircle,
  Play,
  RefreshCcw,
  ScanFace,
  SlidersHorizontal,
  UserRound,
  XCircle,
} from "lucide-react";
import { getPhase4Summary, getThresholdOptions, recognizeImage } from "../api/phase4Client";
import { getSavedModels } from "../api/phase5Client";
import { DropzoneUploader } from "../components/DropzoneUploader";
import { WebcamCapture } from "../components/WebcamCapture";
import { PageHeader } from "../components/ui/PageHeader";
import type { ImageRecognitionResponse, Phase4Summary, ThresholdOptions } from "../types/phase4";
import type { TrainedModel } from "../types/phase5";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

function percentage(value: number | undefined): string {
  return value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
}

function modelSummary(model: TrainedModel | null): string {
  if (!model) return "PCA + Euclidean 1-NN";
  return Object.entries(model.parameters)
    .slice(0, 3)
    .map(([key, value]) => {
      if (key === "n_estimators") return `${value} trees`;
      if (key === "max_depth") return value === null ? "unlimited depth" : `depth ${value}`;
      if (key === "max_features") return value === "sqrt" ? "√n features" : value === "log2" ? "log₂ features" : "all features";
      if (key === "min_samples_leaf") return `leaf ${value}`;
      if (key === "n_neighbors") return `k=${value}`;
      if (key === "weights") return `${value} weights`;
      if (key === "kernel") return `${value} kernel`;
      if (key === "gamma") return `γ=${value}`;
      if (key === "degree") return `degree ${value}`;
      if (key === "max_iter") return `${value} iterations`;
      return `${key.replace(/_/g, " ")} ${value === null ? "all" : value}`;
    })
    .join(" · ");
}

export function Phase4RecognitionPage({
  selectedModel,
  onSelectModel,
}: {
  selectedModel: TrainedModel | null;
  onSelectModel: (model: TrainedModel | null) => void;
}) {
  const [summary, setSummary] = useState<Phase4Summary | null>(null);
  const [thresholdOptions, setThresholdOptions] = useState<ThresholdOptions | null>(null);
  const [threshold, setThreshold] = useState<number | null>(null);
  const [savedModels, setSavedModels] = useState<TrainedModel[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<ImageRecognitionResponse | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([getPhase4Summary(), getThresholdOptions()])
      .then(([nextSummary, nextOptions]) => {
        if (!active) return;
        setSummary(nextSummary);
        setThresholdOptions(nextOptions);
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : "Recognition settings are unavailable.");
      })
      .finally(() => {
        if (active) setLoadingConfig(false);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    getSavedModels()
      .then(({ models }) => {
        if (!active) return;
        setSavedModels(models);
        const preferred = selectedModel
          ? models.find((model) => model.model_id === selectedModel.model_id)
          : undefined;
        onSelectModel(preferred ?? models[0] ?? null);
      })
      .catch((cause: unknown) => {
        if (active) setModelsError(cause instanceof Error ? cause.message : "Could not load saved models.");
      })
      .finally(() => {
        if (active) setModelsLoading(false);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setThreshold(selectedModel?.threshold ?? thresholdOptions?.default_threshold ?? null);
    setResult(null);
  }, [selectedModel?.model_id, thresholdOptions?.default_threshold]);

  async function submitRecognition() {
    if (!file) {
      setError("Choose an image before starting recognition.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError("The image must be 10 MB or smaller.");
      return;
    }
    if (
      threshold === null
      || !Number.isFinite(threshold)
      || threshold < 0
      || (selectedModel !== null && threshold > 1)
    ) {
      setError(selectedModel
        ? "Enter a finite confidence threshold between 0 and 1."
        : "Enter a finite, non-negative rejection threshold.");
      return;
    }

    setBusy(true);
    setError(null);
    try {
      setResult(await recognizeImage(file, threshold, selectedModel?.model_id));
    } catch (cause) {
      setResult(null);
      setError(cause instanceof Error ? cause.message : "Image recognition failed.");
    } finally {
      setBusy(false);
    }
  }

  function selectFile(nextFile: File) {
    setFile(nextFile);
    setResult(null);
    setError(null);
  }

  const recognition = result?.recognition;
  const statusLabel = recognition?.status === "accepted"
    ? "Identity accepted"
    : recognition?.status === "rejected"
      ? "Unknown / rejected"
      : recognition?.status === "no_face"
        ? "No face detected"
        : "Awaiting image";
  const statusTone = recognition?.status === "accepted"
    ? "border-lime-200 bg-lime-50 text-lime-800 dark:border-lime-400/30 dark:bg-lime-400/10 dark:text-lime-200"
    : recognition?.status === "rejected"
      ? "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/10 dark:text-rose-200"
      : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-300";

  return (
    <div className="mx-auto max-w-[1240px] space-y-5 px-5 py-7 md:px-7 md:py-8">
      <PageHeader
        title="Recognize a face"
        description="Auto Hybrid finds one face, projects it into the saved PCA space, and compares it with the gallery. The threshold decides whether the match is accepted."
        meta={
          <>
            <span className="chip"><ScanFace size={12} /> Auto Hybrid</span>
            <span className="chip">{selectedModel?.model_label ?? "Euclidean 1-NN"}</span>
            {threshold !== null ? <span className="chip">threshold <span className="font-mono">{threshold.toFixed(3)}</span></span> : null}
          </>
        }
      />

      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Known identities" value={summary ? String(summary.known_identities.length) : "—"} detail="Gallery classes" />
        <Stat label="Training projections" value={summary ? String(summary.training_samples) : "—"} detail={`${summary?.feature_count ?? "—"} PCA coefficients`} />
        <Stat label="Calibration J" value={selectedModel ? selectedModel.calibration.youden_j.toFixed(3) : thresholdOptions ? thresholdOptions.youden_j.toFixed(3) : "—"} detail={`${percentage(selectedModel?.calibration.known_true_accept_rate ?? thresholdOptions?.known_true_accept_rate)} known accepted`} />
      </div>

      {error ? (
        <div role="alert" className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3 text-[12px] text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/10 dark:text-rose-200">
          <AlertCircle size={16} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}
      {modelsError ? (
        <div role="alert" className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-[12px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-200">
          Could not load the saved model list: {modelsError}
        </div>
      ) : null}

      <div className="grid items-start gap-5 xl:grid-cols-[360px_minmax(0,1fr)]">
        <section className="space-y-3">
          <div className="panel p-4">
            <div className="mb-3 flex items-center gap-2">
              <SlidersHorizontal size={14} className="text-slate-500 dark:text-slate-400" />
              <h2 className="text-[12px] font-semibold text-slate-900 dark:text-slate-100">Recognition model</h2>
            </div>
            <label htmlFor="recognition-model" className="label">Saved model</label>
            <select
              id="recognition-model"
              value={selectedModel?.model_id ?? ""}
              onChange={(event) => {
                const nextModel = savedModels.find((model) => model.model_id === event.target.value) ?? null;
                onSelectModel(nextModel);
                setResult(null);
                setError(null);
              }}
              disabled={modelsLoading}
              className="input mt-1.5"
            >
              <option value="">PCA + Euclidean 1-NN (baseline)</option>
              {selectedModel && !savedModels.some((model) => model.model_id === selectedModel.model_id)
                ? <option value={selectedModel.model_id}>{selectedModel.model_label} · current</option>
                : null}
              {savedModels.map((model) => (
                <option key={model.model_id} value={model.model_id}>
                  {model.model_label} · {modelSummary(model).split(" · ").slice(0, 2).join(" · ")}
                </option>
              ))}
            </select>
            <p className="mt-2 text-[11px] text-slate-500 dark:text-slate-400">
              {modelsLoading
                ? "Loading saved models…"
                : savedModels.length
                  ? "Most recently saved first."
                  : "No classifiers saved; the 1-NN baseline is active."}
            </p>

            <div className="mt-4 border-t border-slate-200 dark:border-slate-800 pt-4">
              <div className="flex items-center justify-between">
                <label htmlFor="threshold" className="label">Rejection threshold</label>
                <button
                  type="button"
                  onClick={() => setThreshold(selectedModel?.threshold ?? thresholdOptions?.default_threshold ?? null)}
                  disabled={!thresholdOptions}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-cyan-800 hover:text-cyan-700 disabled:opacity-40 dark:text-cyan-300 dark:hover:text-cyan-200"
                >
                  <RefreshCcw size={11} /> Calibrated
                </button>
              </div>
              <input
                id="threshold"
                type="number"
                min="0"
                max={selectedModel ? "1" : undefined}
                step="0.01"
                value={threshold ?? ""}
                onChange={(event) => setThreshold(event.target.value === "" ? null : Number(event.target.value))}
                disabled={loadingConfig || !thresholdOptions}
                className="input mt-1.5 font-mono"
              />
              {selectedModel ? (
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={Math.min(1, Math.max(0, threshold ?? 0))}
                  onChange={(event) => setThreshold(Number(event.target.value))}
                  className="mt-3 w-full accent-cyan-600 dark:accent-cyan-300"
                  aria-label="Threshold slider"
                />
              ) : null}
              <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                {selectedModel
                  ? "Confidence below this value is rejected as unknown."
                  : "Distance above this value is reported as unknown."}
              </p>
            </div>
          </div>

          <div className="panel p-4">
            <h2 className="mb-3 text-[12px] font-semibold text-slate-900 dark:text-slate-100">Image input</h2>
            <DropzoneUploader file={file} onFile={selectFile} />
            <div className="mt-3">
              <WebcamCapture onCapture={selectFile} />
            </div>
            {file ? <p className="mt-2 truncate text-[11px] text-slate-500 dark:text-slate-400">{file.name} · {(file.size / (1024 * 1024)).toFixed(2)} MB</p> : null}
          </div>

          <button
            type="button"
            onClick={() => void submitRecognition()}
            disabled={!file || busy || loadingConfig || threshold === null}
            className="btn-primary w-full py-2.5"
          >
            {busy ? <LoaderCircle size={16} className="animate-spin" /> : <Play size={15} fill="currentColor" />}
            {busy ? "Recognizing…" : loadingConfig ? "Loading settings…" : "Recognize face"}
          </button>
        </section>

        <section className="panel min-w-0 p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Recognition result</h2>
              <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                Auto Hybrid → saved PCA space → {selectedModel?.model_label ?? "Euclidean 1-NN"}
              </p>
            </div>
            <span className={`rounded-full border px-2.5 py-1 text-[11px] font-medium ${statusTone}`}>{statusLabel}</span>
          </div>

          {result ? (
            <div className="space-y-4">
              <div className={`rounded-xl border p-4 ${recognition?.status === "accepted" ? "border-lime-200 bg-lime-50/60 dark:border-lime-400/30 dark:bg-lime-400/10" : recognition?.status === "rejected" ? "border-rose-200 bg-rose-50/60 dark:border-rose-400/30 dark:bg-rose-400/10" : "border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950/60"}`}>
                <div className="flex items-center gap-3">
                  {recognition?.status === "accepted"
                    ? <CheckCircle2 className="text-lime-700 dark:text-lime-300" size={22} />
                    : recognition?.status === "rejected"
                      ? <XCircle className="text-rose-600 dark:text-rose-300" size={22} />
                      : <CircleHelp className="text-slate-400" size={22} />}
                  <div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">Predicted identity</p>
                    <p className="text-[20px] font-semibold tracking-tight text-slate-950 dark:text-white">
                      {recognition?.predicted_label !== null && recognition?.predicted_label !== undefined
                        ? `Identity ${recognition.predicted_label}`
                        : recognition?.status === "no_face" ? "No face found" : "Unknown"}
                    </p>
                  </div>
                </div>
                {recognition?.status === "rejected" && recognition.nearest_label !== null ? (
                  <p className="mt-2 text-[12px] text-slate-600 dark:text-slate-300">
                    Nearest gallery identity was {recognition.nearest_label}, but it did not pass the threshold.
                  </p>
                ) : null}
              </div>

              <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_240px]">
                <div className="space-y-3">
                  <div className="grid grid-cols-3 gap-2">
                    {recognition?.score !== null && recognition?.score !== undefined ? (
                      <Cell label="Known confidence" value={`${(recognition.score * 100).toFixed(1)}%`} />
                    ) : recognition?.minimum_distance !== null && recognition?.minimum_distance !== undefined ? (
                      <Cell label="Min. distance" value={recognition.minimum_distance.toFixed(3)} />
                    ) : <Cell label="Score" value="—" />}
                    <Cell label="Threshold" value={recognition?.threshold?.toFixed(3) ?? "—"} />
                    <Cell label="Detector" value={`${result.inference_ms.toFixed(1)} ms`} />
                  </div>
                  <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3">
                    <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
                      {recognition?.status === "accepted"
                        ? "The nearest gallery match passed the calibrated acceptance threshold."
                        : recognition?.status === "rejected"
                          ? "The face is treated as unknown because the match fell on the reject side of the threshold."
                          : "Try a clear, front-facing image with one visible face."}
                    </p>
                  </div>
                </div>

                <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60">
                  <div className="border-b border-slate-200 dark:border-slate-800 px-3 py-2 text-[10px] font-medium text-slate-500 dark:text-slate-400">Detected crop</div>
                  <div className="flex min-h-[190px] items-center justify-center p-3">
                    {result.cropped_face_base64
                      ? <img src={result.cropped_face_base64} alt="Detected face crop" className="max-h-[260px] w-full rounded-lg object-contain" />
                      : <div className="text-center text-[11px] text-slate-500 dark:text-slate-400"><ScanFace size={22} className="mx-auto mb-2 opacity-50" />No crop available</div>}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 dark:border-slate-800 pt-3 text-[10px] text-slate-500 dark:text-slate-400">
                <span>{recognition?.model_type?.replace(/_/g, " ") ?? result.method_used.replace(/_/g, " ")} · {summary?.feature_count ?? "—"} PCA coefficients</span>
                {result.box ? <span>Box {result.box.width} × {result.box.height}px</span> : <span>Recognition skipped — no face detected</span>}
              </div>
            </div>
          ) : (
            <div className="grid min-h-[420px] place-items-center rounded-xl border border-dashed border-slate-300 bg-slate-50/50 p-8 text-center dark:border-slate-700 dark:bg-slate-950/40">
              <div className="max-w-sm">
                <div className="mx-auto grid h-12 w-12 place-items-center rounded-xl bg-white text-cyan-800 shadow-panel dark:bg-slate-900 dark:text-cyan-300 dark:shadow-none">
                  <UserRound size={22} />
                </div>
                <p className="mt-3 text-[13px] font-medium text-slate-900 dark:text-slate-100">Ready to recognize</p>
                <p className="mt-1 text-[12px] leading-relaxed text-slate-500 dark:text-slate-400">
                  Choose an image on the left, keep the calibrated threshold or adjust it, then run recognition.
                </p>
                <ol className="mt-4 space-y-1.5 text-left text-[11px] text-slate-600 dark:text-slate-300">
                  <li><span className="mr-1.5 font-mono text-slate-400">1</span> Detect one face</li>
                  <li><span className="mr-1.5 font-mono text-slate-400">2</span> Project into the saved PCA space</li>
                  <li><span className="mr-1.5 font-mono text-slate-400">3</span> Match or reject against the threshold</li>
                </ol>
              </div>
            </div>
          )}
        </section>
      </div>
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

function Cell({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-2.5">
      <p className="text-[10px] text-slate-500 dark:text-slate-400">{label}</p>
      <p className="mt-0.5 truncate font-mono text-[12px] font-medium text-slate-900 dark:text-slate-100 tabular-nums">{value}</p>
    </div>
  );
}
