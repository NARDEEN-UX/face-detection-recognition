import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, CircleHelp, LoaderCircle, Play, RefreshCcw, ScanFace, SlidersHorizontal, UserRound, XCircle } from "lucide-react";
import { getPhase4Summary, getThresholdOptions, recognizeImage } from "../api/phase4Client";
import { getSavedModels } from "../api/phase5Client";
import { DropzoneUploader } from "../components/DropzoneUploader";
import { WebcamCapture } from "../components/WebcamCapture";
import type { DetectionMethod, ImageRecognitionResponse, Phase4Summary, ThresholdOptions } from "../types/phase4";
import type { TrainedModel } from "../types/phase5";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const DETECTION_METHODS: Array<{ value: DetectionMethod; label: string }> = [
  { value: "auto", label: "Auto Hybrid" },
  { value: "haar_calibrated", label: "Haar · calibrated" },
  { value: "haar_raw", label: "Haar · raw" },
  { value: "skin", label: "Skin segmentation" },
];

function percentage(value: number | undefined): string {
  return value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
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
  const [detectionMethod, setDetectionMethod] = useState<DetectionMethod>("auto");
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
      setResult(await recognizeImage(file, threshold, selectedModel?.model_id, detectionMethod));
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
  const statusClass = recognition?.status === "accepted"
    ? "border-lime-300 bg-lime-50 text-lime-700 dark:border-lime-400/20 dark:bg-lime-400/10 dark:text-lime-300"
    : recognition?.status === "rejected"
      ? "border-rose-300 bg-rose-50 text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/10 dark:text-rose-300"
      : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300";

  return (
    <div className="mx-auto max-w-[1500px] p-5 md:p-8">
      <header className="mb-6">
        <div className="mb-2 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-lime-600 dark:text-lime-300">
          <span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Tab 1 · Recognition + detection
        </div>
        <h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Choose how to detect and recognize</h2>
        <p className="mt-2 max-w-2xl text-sm text-slate-500 dark:text-slate-400">
          Select a detection algorithm and a saved recognition model. With no saved model selected, recognition uses the PCA + Euclidean 1-NN baseline.
        </p>
      </header>

      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <SummaryCard label="Known identities" value={summary ? String(summary.known_identities.length) : "—"} detail="Gallery classes" />
        <SummaryCard label="Training projections" value={summary ? String(summary.training_samples) : "—"} detail={`${summary?.feature_count ?? "—"} PCA coefficients`} />
        <SummaryCard label="Selected model" value={selectedModel?.model_label ?? "Euclidean 1-NN"} detail={selectedModel ? "Saved Phase 5 model" : "Phase 4 baseline"} />
        <SummaryCard label="Calibrated threshold" value={selectedModel ? selectedModel.threshold.toFixed(3) : thresholdOptions ? thresholdOptions.default_threshold.toFixed(2) : "—"} detail="Youden's J operating point" />
        <SummaryCard label="Calibration J" value={selectedModel ? selectedModel.calibration.youden_j.toFixed(3) : thresholdOptions ? thresholdOptions.youden_j.toFixed(3) : "—"} detail={`${percentage(selectedModel?.calibration.known_true_accept_rate ?? thresholdOptions?.known_true_accept_rate)} known acceptance`} />
      </div>

      {error ? (
        <div role="alert" className="mb-5 flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/5 dark:text-rose-300">
          <AlertCircle size={17} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}
      {modelsError ? (
        <div role="alert" className="mb-5 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800 dark:border-amber-400/20 dark:bg-amber-400/5 dark:text-amber-200">
          Could not load the saved model list: {modelsError}
        </div>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(320px,420px)_minmax(0,1fr)]">
        <section className="space-y-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-500">Detection and recognition</h3>
            <label htmlFor="recognition-detector" className="mb-1.5 block text-[11px] font-semibold text-slate-500 dark:text-slate-400">Detection algorithm</label>
            <select
              id="recognition-detector"
              value={detectionMethod}
              onChange={(event) => { setDetectionMethod(event.target.value as DetectionMethod); setResult(null); }}
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm font-semibold text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
            >
              {DETECTION_METHODS.map((method) => <option key={method.value} value={method.value}>{method.label}</option>)}
            </select>

            <label htmlFor="recognition-model" className="mb-1.5 mt-4 block text-[11px] font-semibold text-slate-500 dark:text-slate-400">Recognition model</label>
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
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm font-semibold text-slate-900 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
            >
              <option value="">PCA + Euclidean 1-NN (Method A)</option>
              {selectedModel && !savedModels.some((model) => model.model_id === selectedModel.model_id)
                ? <option value={selectedModel.model_id}>{selectedModel.model_label} · current selection</option>
                : null}
              {savedModels.map((model) => (
                <option key={model.model_id} value={model.model_id}>
                  {model.model_label} · {JSON.stringify(model.parameters)}
                </option>
              ))}
            </select>
            <p className="mt-2 text-[10px] text-slate-400">
              {modelsLoading
                ? "Loading saved models…"
                : savedModels.length
                  ? "Models are ordered by most recently saved."
                  : "No saved classifiers found; the 1-NN baseline is active."}
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Image input</h3>
              <span className="rounded-full bg-slate-100 px-2 py-1 text-[9px] font-bold text-slate-500 dark:bg-slate-800">JPG · PNG · up to 10 MB</span>
            </div>
            <DropzoneUploader file={file} onFile={selectFile} />
            <div className="mt-3">
              <WebcamCapture onCapture={selectFile} />
            </div>
            {file ? <p className="mt-3 truncate text-[11px] text-slate-400">{file.name} · {(file.size / (1024 * 1024)).toFixed(2)} MB</p> : null}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center gap-2">
              <SlidersHorizontal size={15} className="text-cyan-500" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">Unknown rejection threshold</h3>
            </div>
            <p className="mb-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              {selectedModel
                ? "Predictions below this known-face confidence are rejected as unknown."
                : "Faces farther than this Euclidean distance are reported as unknown."} Lower thresholds reject more uncertain matches.
            </p>
            <div className="flex items-center gap-2">
              <input
                type="number"
                min="0"
                max={selectedModel ? "1" : undefined}
                step="0.1"
                value={threshold ?? ""}
                onChange={(event) => setThreshold(event.target.value === "" ? null : Number(event.target.value))}
                disabled={loadingConfig || !thresholdOptions}
                aria-label="Unknown rejection threshold"
                className="min-w-0 flex-1 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 font-mono text-sm text-slate-900 outline-none focus:border-cyan-400 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              <button
                type="button"
                onClick={() => setThreshold(selectedModel?.threshold ?? thresholdOptions?.default_threshold ?? null)}
                disabled={!thresholdOptions}
                className="flex items-center gap-2 rounded-xl border border-slate-200 px-3 py-2.5 text-[11px] font-bold text-slate-600 transition hover:border-cyan-300 hover:text-cyan-600 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300"
              >
                <RefreshCcw size={13} /> Calibrated
              </button>
            </div>
            {selectedModel ? (
              <p className="mt-3 text-[10px] text-slate-400">
                Calibration: {percentage(selectedModel.calibration.known_true_accept_rate)} known accepted · {percentage(selectedModel.calibration.unknown_false_accept_rate)} unknown false accepts
              </p>
            ) : thresholdOptions ? (
              <p className="mt-3 text-[10px] text-slate-400">
                Calibration: {percentage(thresholdOptions.known_true_accept_rate)} known accepted · {percentage(thresholdOptions.unknown_false_accept_rate)} unknown false accepts
              </p>
            ) : null}
          </div>

          <button
            type="button"
            onClick={() => void submitRecognition()}
            disabled={!file || busy || loadingConfig || threshold === null}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-950 px-4 py-3.5 text-sm font-bold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-cyan-400 dark:text-slate-950"
          >
            {busy ? <LoaderCircle size={17} className="animate-spin" /> : <Play size={16} fill="currentColor" />}
            {busy ? "Recognizing…" : loadingConfig ? "Loading model settings…" : "Recognize face"}
          </button>
        </section>

        <section className="min-w-0 rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Recognition result</h3>
              <p className="mt-1 text-[11px] text-slate-400">
                {DETECTION_METHODS.find((method) => method.value === result?.method_used)?.label ?? "Detection"} · saved PCA space · {selectedModel?.model_label ?? "Euclidean 1-NN"}
              </p>
            </div>
            <span className={`rounded-full border px-3 py-1.5 text-[10px] font-bold ${statusClass}`}>{statusLabel}</span>
          </div>

          {result ? (
            <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(220px,0.8fr)]">
              <div className="space-y-4">
                <div className={`rounded-2xl p-5 ${recognition?.status === "accepted" ? "bg-lime-50 dark:bg-lime-400/5" : recognition?.status === "rejected" ? "bg-rose-50 dark:bg-rose-400/5" : "bg-slate-50 dark:bg-slate-800/60"}`}>
                  <div className="flex items-center gap-3">
                    {recognition?.status === "accepted"
                      ? <CheckCircle2 className="text-lime-600 dark:text-lime-300" size={24} />
                      : recognition?.status === "rejected"
                        ? <XCircle className="text-rose-500" size={24} />
                        : <CircleHelp className="text-slate-400" size={24} />}
                    <div>
                      <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Predicted identity</p>
                      <p className="mt-1 text-2xl font-black text-slate-950 dark:text-white">
                        {recognition?.predicted_label !== null && recognition?.predicted_label !== undefined
                          ? `Identity ${recognition.predicted_label}`
                          : recognition?.status === "no_face" ? "No face found" : "Unknown"}
                      </p>
                    </div>
                  </div>
                  {recognition?.status === "rejected" && recognition.nearest_label !== null ? (
                    <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">Nearest gallery identity was {recognition.nearest_label}, but it exceeded the rejection threshold.</p>
                  ) : null}
                </div>

                {recognition?.score !== null && recognition?.score !== undefined ? (
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <ResultMetric label="Known confidence" value={`${(recognition.score * 100).toFixed(1)}%`} />
                    <ResultMetric label="Threshold" value={recognition.threshold?.toFixed(3) ?? "—"} />
                    <ResultMetric label="Detector time" value={`${result.inference_ms.toFixed(1)} ms`} />
                  </div>
                ) : recognition?.minimum_distance !== null && recognition?.minimum_distance !== undefined ? (
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <ResultMetric label="Minimum distance" value={recognition.minimum_distance.toFixed(3)} />
                    <ResultMetric label="Threshold" value={recognition.threshold?.toFixed(3) ?? "—"} />
                    <ResultMetric label="Detector time" value={`${result.inference_ms.toFixed(1)} ms`} />
                  </div>
                ) : (
                  <div className="rounded-xl border border-slate-200 p-4 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    Try a clear, front-facing image with one visible face.
                  </div>
                )}
              </div>

              <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                <div className="border-b border-slate-200 px-3 py-2 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800">Detected crop</div>
                <div className="flex min-h-[220px] items-center justify-center p-3">
                  {result.cropped_face_base64
                    ? <img src={result.cropped_face_base64} alt="Detected face crop" className="max-h-[320px] w-full rounded-xl object-contain" />
                    : <div className="text-center text-xs text-slate-400"><ScanFace size={24} className="mx-auto mb-2 opacity-50" />No crop available</div>}
                </div>
              </div>
            </div>
          ) : (
            <div className="grid min-h-[360px] place-items-center rounded-2xl border border-dashed border-slate-300 bg-slate-50/60 p-8 text-center dark:border-slate-700 dark:bg-slate-950/50">
              <div>
                <div className="mx-auto mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-white text-cyan-500 shadow-sm dark:bg-slate-900"><UserRound size={25} /></div>
                <p className="text-sm font-bold text-slate-700 dark:text-slate-200">Ready to recognize</p>
                <p className="mt-2 max-w-sm text-xs leading-relaxed text-slate-400">Choose an image, keep the calibrated threshold or adjust it, then run {selectedModel?.model_label ?? "Euclidean nearest-neighbor"} recognition.</p>
              </div>
            </div>
          )}

          {result ? (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-4 text-[10px] text-slate-400 dark:border-slate-800">
              <span>{recognition?.model_type?.replace(/_/g, " ") ?? result.method_used.replace(/_/g, " ")} · {summary?.feature_count ?? "—"} PCA coefficients</span>
              {result.box ? <span>Box: {result.box.width} × {result.box.height}px</span> : <span>Recognition skipped because no face was detected</span>}
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}

function SummaryCard({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p>
      <p className="mt-2 text-2xl font-black tracking-tight text-slate-950 dark:text-white">{value}</p>
      <p className="mt-1 text-[10px] text-slate-400">{detail}</p>
    </div>
  );
}

function ResultMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-800 dark:bg-slate-900">
      <p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p>
      <p className="mt-1 truncate font-mono text-xs font-bold text-slate-800 dark:text-white">{value}</p>
    </div>
  );
}
