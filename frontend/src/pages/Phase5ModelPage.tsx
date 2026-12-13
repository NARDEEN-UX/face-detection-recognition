import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, Database, LoaderCircle, Play, RotateCcw } from "lucide-react";
import { getModelOptions, getSavedModels, trainModel } from "../api/phase5Client";
import type { AppView } from "../components/Sidebar";
import type { ModelOptions, ModelParameters, ModelType, TrainedModel } from "../types/phase5";

type ParameterField = {
  key: string;
  label: string;
  type: "number" | "text" | "nullable-number" | "select";
  options?: Array<{ label: string; value: string }>;
  step?: string;
  min?: number;
};

const parameterFields: Record<ModelType, ParameterField[]> = {
  svm: [
    { key: "kernel", label: "Kernel", type: "select", options: ["linear", "rbf", "poly", "sigmoid"].map((value) => ({ label: value, value })) },
    { key: "C", label: "Regularization C", type: "number", min: 0.001, step: "0.1" },
    { key: "gamma", label: "Gamma (scale, auto, or number)", type: "text" },
    { key: "degree", label: "Polynomial degree", type: "number", min: 1, step: "1" },
  ],
  logistic_regression: [
    { key: "C", label: "Regularization C", type: "number", min: 0.001, step: "0.1" },
    { key: "solver", label: "Solver", type: "select", options: ["lbfgs", "liblinear", "newton-cg", "sag", "saga"].map((value) => ({ label: value, value })) },
    { key: "max_iter", label: "Maximum iterations", type: "number", min: 1, step: "100" },
  ],
  knn: [
    { key: "n_neighbors", label: "Neighbors (k)", type: "number", min: 1, step: "1" },
    { key: "weights", label: "Neighbor weighting", type: "select", options: ["uniform", "distance"].map((value) => ({ label: value, value })) },
    { key: "metric", label: "Distance metric", type: "select", options: ["minkowski", "euclidean", "manhattan", "cosine"].map((value) => ({ label: value, value })) },
    { key: "p", label: "Minkowski p", type: "number", min: 1, step: "1" },
  ],
  lda: [
    { key: "shrinkage", label: "Shrinkage (auto or 0–1)", type: "text" },
  ],
  random_forest: [
    { key: "n_estimators", label: "Number of trees", type: "number", min: 1, step: "25" },
    { key: "max_depth", label: "Maximum depth (blank = unlimited)", type: "nullable-number", min: 1, step: "1" },
    { key: "min_samples_leaf", label: "Minimum samples per leaf", type: "number", min: 1, step: "1" },
    { key: "max_features", label: "Features per split", type: "select", options: [{ label: "Square root", value: "sqrt" }, { label: "Log₂", value: "log2" }, { label: "All features", value: "null" }] },
  ],
  extra_trees: [
    { key: "n_estimators", label: "Number of trees", type: "number", min: 1, step: "25" },
    { key: "max_depth", label: "Maximum depth (blank = unlimited)", type: "nullable-number", min: 1, step: "1" },
    { key: "min_samples_leaf", label: "Minimum samples per leaf", type: "number", min: 1, step: "1" },
    { key: "max_features", label: "Features per split", type: "select", options: [{ label: "Square root", value: "sqrt" }, { label: "Log₂", value: "log2" }, { label: "All features", value: "null" }] },
  ],
};

function inputValue(value: string | number | null | undefined): string {
  return value === null || value === undefined ? "" : String(value);
}

function requestParameters(modelType: ModelType, values: ModelParameters): ModelParameters {
  const result: ModelParameters = { ...values };
  for (const field of parameterFields[modelType]) {
    const value = values[field.key];
    if (field.type === "number") {
      result[field.key] = Number(value);
    } else if (field.type === "nullable-number") {
      result[field.key] = value === "" || value === null ? null : Number(value);
    } else if (field.type === "text" && typeof value === "string" && value.trim() !== "") {
      const numeric = Number(value);
      if (Number.isFinite(numeric)) result[field.key] = numeric;
    } else if (field.key === "max_features" && value === "null") {
      result[field.key] = null;
    }
  }
  return result;
}

export function Phase5ModelPage({
  selectedModel,
  onSelectModel,
  onNavigate,
}: {
  selectedModel: TrainedModel | null;
  onSelectModel: (model: TrainedModel | null) => void;
  onNavigate: (view: AppView) => void;
}) {
  const [options, setOptions] = useState<ModelOptions | null>(null);
  const [savedModels, setSavedModels] = useState<TrainedModel[]>([]);
  const [modelType, setModelType] = useState<ModelType>("svm");
  const [parameters, setParameters] = useState<ModelParameters>({});
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [savedModelsError, setSavedModelsError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const currentOption = useMemo(
    () => options?.models.find((model) => model.model_type === modelType),
    [modelType, options],
  );

  useEffect(() => {
    let active = true;
    Promise.allSettled([getModelOptions(), getSavedModels()])
      .then(([modelOptions, saved]) => {
        if (!active) return;
        if (modelOptions.status === "fulfilled") {
          setOptions(modelOptions.value);
          const selected = modelOptions.value.models[0];
          if (selected) {
            setModelType(selected.model_type);
            setParameters(selected.default_parameters);
          }
        } else {
          setError(modelOptions.reason instanceof Error ? modelOptions.reason.message : "Could not load model options.");
        }
        if (saved.status === "fulfilled") {
          setSavedModels(saved.value.models);
        } else {
          setSavedModelsError(saved.reason instanceof Error ? saved.reason.message : "Could not load saved models.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!selectedModel) return;
    setModelType(selectedModel.model_type);
    setParameters(selectedModel.parameters);
  }, [selectedModel?.model_id]);

  function changeModelType(nextType: ModelType) {
    setModelType(nextType);
    const defaults = options?.models.find((item) => item.model_type === nextType)?.default_parameters;
    if (defaults) setParameters(defaults);
    setNotice(null);
    setError(null);
  }

  async function submitTraining() {
    if (!currentOption) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await trainModel(
        modelType,
        requestParameters(modelType, parameters),
        force,
      );
      onSelectModel(result);
      setSavedModels((current) => [
        result,
        ...current.filter((item) => item.model_id !== result.model_id),
      ]);
      setSavedModelsError(null);
      setNotice(
        result.reused
          ? "Exact saved configuration found and loaded."
          : "Model trained, calibrated, and saved under AI_models.",
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Model training failed.");
    } finally {
      setBusy(false);
    }
  }

  function useSavedModel(model: TrainedModel) {
    onSelectModel(model);
    setModelType(model.model_type);
    setParameters(model.parameters);
    setError(null);
    setNotice("Saved model selected. It will be used for evaluation and recognition.");
  }

  const fields = parameterFields[modelType];

  return (
    <div className="mx-auto max-w-[1300px] space-y-5 p-5 md:p-8">
      <header>
        <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.2em] text-violet-600 dark:text-violet-300">Method A · Select and save a recognition method</p>
        <h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Choose PCA or a classifier</h2>
        <p className="mt-2 max-w-3xl text-sm text-slate-500 dark:text-slate-400">
          Configure a classifier, train or load its exact saved configuration, then evaluate and use that selected model for face recognition.
        </p>
      </header>

      {error ? <Message error>{error}</Message> : null}
      {notice ? <Message>{notice}</Message> : null}

      <section className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-cyan-200 bg-cyan-50 p-4 dark:border-cyan-400/20 dark:bg-cyan-400/5">
        <div>
          <p className="text-xs font-bold text-slate-900 dark:text-white">PCA + Euclidean 1-NN</p>
          <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">Use the saved PCA components and nearest-neighbor recognition without training a classifier.</p>
          <p className="mt-2 text-[10px] font-bold text-cyan-700 dark:text-cyan-300">{selectedModel ? "Not currently active" : "Currently active for evaluation and recognition"}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={() => { onSelectModel(null); setNotice("PCA + Euclidean 1-NN selected for evaluation and recognition."); setError(null); }} className="rounded-xl border border-cyan-300 px-3 py-2 text-[11px] font-bold text-cyan-800 dark:border-cyan-400/30 dark:text-cyan-200">Use PCA + Euclidean</button>
          {!selectedModel ? <button type="button" onClick={() => onNavigate("phase6")} className="rounded-xl bg-rose-100 px-3 py-2 text-[11px] font-bold text-rose-700 dark:bg-rose-400/10 dark:text-rose-300">Evaluate</button> : null}
          {!selectedModel ? <button type="button" onClick={() => onNavigate("phase4")} className="rounded-xl bg-lime-100 px-3 py-2 text-[11px] font-bold text-lime-700 dark:bg-lime-400/10 dark:text-lime-300">Recognize</button> : null}
        </div>
      </section>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(300px,0.9fr)]">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-5">
            <label htmlFor="model-type" className="mb-2 block text-xs font-bold uppercase tracking-wider text-slate-500">Classifier</label>
            <select
              id="model-type"
              value={modelType}
              onChange={(event) => changeModelType(event.target.value as ModelType)}
              disabled={loading || !options}
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-3 text-sm font-semibold text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
            >
              {options?.models.map((model) => <option key={model.model_type} value={model.model_type}>{model.label}</option>)}
            </select>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            {fields.map((field) => (
              <label key={field.key} className="block">
                <span className="mb-1.5 block text-[11px] font-semibold text-slate-500 dark:text-slate-400">{field.label}</span>
                {field.type === "select" ? (
                  <select
                    value={inputValue(parameters[field.key])}
                    onChange={(event) => setParameters((current) => ({ ...current, [field.key]: event.target.value }))}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  >
                    {field.options?.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
                  </select>
                ) : (
                  <input
                    type={field.type === "number" || field.type === "nullable-number" ? "number" : "text"}
                    min={field.min}
                    step={field.step}
                    value={inputValue(parameters[field.key])}
                    onChange={(event) => setParameters((current) => ({ ...current, [field.key]: event.target.value }))}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  />
                )}
              </label>
            ))}
          </div>

          <label className="mt-5 flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <input type="checkbox" checked={force} onChange={(event) => setForce(event.target.checked)} />
            Force retraining even if this exact model is already saved
          </label>

          <button
            type="button"
            onClick={() => void submitTraining()}
            disabled={busy || loading || !currentOption}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-violet-600 px-4 py-3 text-sm font-bold text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-violet-400 dark:text-slate-950"
          >
            {busy ? <LoaderCircle size={16} className="animate-spin" /> : <Play size={15} fill="currentColor" />}
            {busy ? "Training and calibrating…" : "Train or load exact model"}
          </button>
        </section>

        <div className="space-y-5">
          <section className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="mb-4 text-sm font-bold text-slate-900 dark:text-white">Selected model</h3>
            {selectedModel ? (
              <>
                <div className="flex items-start gap-3">
                  <CheckCircle2 className="mt-0.5 shrink-0 text-lime-500" size={19} />
                  <div className="min-w-0">
                    <p className="font-bold text-slate-900 dark:text-white">{selectedModel.model_label}</p>
                    <p className="mt-1 break-all font-mono text-[10px] text-slate-400">{selectedModel.model_id}</p>
                  </div>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-3">
                  <MiniMetric label="Default threshold" value={selectedModel.threshold.toFixed(4)} />
                  <MiniMetric label="Calibration J" value={selectedModel.calibration.youden_j.toFixed(3)} />
                </div>
                <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  This saved model is ready for Phase 6 evaluation and Phase 4 recognition.
                </p>
                <div className="mt-4 flex flex-wrap gap-2">
                  <button onClick={() => onNavigate("phase6")} className="rounded-lg bg-rose-100 px-3 py-2 text-[11px] font-bold text-rose-700 dark:bg-rose-400/10 dark:text-rose-300">Evaluate model</button>
                  <button onClick={() => onNavigate("phase4")} className="rounded-lg bg-lime-100 px-3 py-2 text-[11px] font-bold text-lime-700 dark:bg-lime-400/10 dark:text-lime-300">Recognize faces</button>
                  <button onClick={() => onSelectModel(null)} className="rounded-lg border border-slate-200 px-3 py-2 text-[11px] font-bold text-slate-500 dark:border-slate-700">Clear selection</button>
                </div>
              </>
            ) : (
              <p className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">No classifier selected yet. Train or load one to continue to evaluation and recognition.</p>
            )}
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center gap-2">
              <Database size={16} className="text-cyan-500" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Saved configurations</h3>
            </div>
            {savedModels.length ? (
              <div className="max-h-72 space-y-2 overflow-auto">
                {savedModels.map((model) => (
                  <div key={model.model_id} className="flex items-center justify-between gap-3 rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                    <div className="min-w-0">
                      <p className="truncate text-xs font-bold text-slate-800 dark:text-white">{model.model_label}</p>
                      <p className="truncate font-mono text-[9px] text-slate-400">{JSON.stringify(model.parameters)}</p>
                    </div>
                    <button onClick={() => useSavedModel(model)} className="shrink-0 rounded-lg border border-cyan-200 px-2.5 py-1.5 text-[10px] font-bold text-cyan-700 dark:border-cyan-400/20 dark:text-cyan-300">Use</button>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500 dark:text-slate-400">{savedModelsError ?? (loading ? "Loading saved models…" : "Models are saved in the repository’s AI_models folder after training.")}</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

function Message({ children, error = false }: { children: string; error?: boolean }) {
  const Icon = error ? AlertCircle : CheckCircle2;
  return (
    <div role={error ? "alert" : "status"} className={`flex items-center gap-2 rounded-xl border p-3 text-xs ${error ? "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/5 dark:text-rose-300" : "border-lime-200 bg-lime-50 text-lime-700 dark:border-lime-400/20 dark:bg-lime-400/5 dark:text-lime-300"}`}>
      {error ? <Icon size={15} /> : <RotateCcw size={15} />}
      {children}
    </div>
  );
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-950"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">{value}</p></div>;
}
