import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, Database, LoaderCircle, Play, RotateCcw, Trash2 } from "lucide-react";
import { deleteSavedModel, getModelOptions, getSavedModels, trainModel } from "../api/phase5Client";
import { PageHeader } from "../components/ui/PageHeader";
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

function chipText(key: string, value: string | number | null): string {
  if (value === null) return key === "max_features" ? "all features" : `${key} auto`;
  if (key === "max_features") {
    if (value === "sqrt") return "√n features";
    if (value === "log2") return "log₂ features";
  }
  return `${key.replace(/_/g, " ")} ${typeof value === "number" && !Number.isInteger(value) ? value.toFixed(2) : value}`;
}

export function Phase5ModelPage({
  selectedModel,
  onSelectModel,
}: {
  selectedModel: TrainedModel | null;
  onSelectModel: (model: TrainedModel | null) => void;
}) {
  const [options, setOptions] = useState<ModelOptions | null>(null);
  const [savedModels, setSavedModels] = useState<TrainedModel[]>([]);
  const [modelType, setModelType] = useState<ModelType>("svm");
  const [parameters, setParameters] = useState<ModelParameters>({});
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [deletingModelId, setDeletingModelId] = useState<string | null>(null);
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
          const preferred = selectedModel
            ? modelOptions.value.models.find((item) => item.model_type === selectedModel.model_type)
            : undefined;
          const initial = preferred ?? modelOptions.value.models[0];
          if (initial) {
            setModelType(initial.model_type);
            setParameters(preferred ? selectedModel!.parameters : initial.default_parameters);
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

  async function removeModel(model: TrainedModel) {
    if (!window.confirm(`Delete ${model.model_label} and its saved configuration? This cannot be undone.`)) return;
    setDeletingModelId(model.model_id);
    setError(null);
    setNotice(null);
    try {
      await deleteSavedModel(model.model_id);
      setSavedModels((current) => current.filter((saved) => saved.model_id !== model.model_id));
      if (selectedModel?.model_id === model.model_id) onSelectModel(null);
      setNotice(`${model.model_label} was deleted.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : `Could not delete ${model.model_label}.`);
    } finally {
      setDeletingModelId(null);
    }
  }

  const fields = parameterFields[modelType];

  return (
    <div className="mx-auto max-w-[1180px] space-y-5 px-5 py-7 md:px-7 md:py-8">
      <PageHeader
        title="Train a classifier"
        description="Fit a classifier on the saved PCA projections. Training also calibrates a rejection threshold on out-of-fold scores, then saves the model for recognition and evaluation."
        meta={
          <>
            <span className="chip">{selectedModel?.model_label ?? "No model selected"}</span>
            <span className="chip">{savedModels.length} saved</span>
          </>
        }
      />

      {error ? <Message error>{error}</Message> : null}
      {notice ? <Message>{notice}</Message> : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(320px,0.9fr)]">
        <section className="panel p-5">
          <div className="mb-4">
            <label htmlFor="model-type" className="label">Classifier</label>
            <select
              id="model-type"
              value={modelType}
              onChange={(event) => changeModelType(event.target.value as ModelType)}
              disabled={loading || !options}
              className="input mt-1.5"
            >
              {options?.models.map((model) => <option key={model.model_type} value={model.model_type}>{model.label}</option>)}
            </select>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            {fields.map((field) => (
              <label key={field.key} className="block">
                <span className="label mb-1.5 block">{field.label}</span>
                {field.type === "select" ? (
                  <select
                    value={inputValue(parameters[field.key])}
                    onChange={(event) => setParameters((current) => ({ ...current, [field.key]: event.target.value }))}
                    className="input"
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
                    className="input"
                  />
                )}
              </label>
            ))}
          </div>

          <label className="mt-5 flex items-center gap-2 text-[12px] text-slate-600 dark:text-slate-300">
            <input type="checkbox" checked={force} onChange={(event) => setForce(event.target.checked)} className="accent-cyan-600 dark:accent-cyan-300" />
            Force retraining even if this exact model is already saved
          </label>

          <button
            type="button"
            onClick={() => void submitTraining()}
            disabled={busy || loading || !currentOption || deletingModelId !== null}
            className="btn-primary mt-5 w-full py-2.5"
          >
            {busy ? <LoaderCircle size={16} className="animate-spin" /> : <Play size={15} fill="currentColor" />}
            {busy ? "Training and calibrating…" : "Train or load exact model"}
          </button>
        </section>

        <section className="panel p-5">
          <div className="mb-3 flex items-center gap-2">
            <Database size={15} className="text-slate-500 dark:text-slate-400" />
            <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Saved configurations</h2>
          </div>
          {savedModels.length ? (
            <ul className="max-h-[560px] space-y-2 overflow-auto pr-1">
              {savedModels.map((model) => {
                const active = selectedModel?.model_id === model.model_id;
                return (
                  <li key={model.model_id} className={`rounded-xl border p-3 transition ${active ? "border-cyan-300 bg-cyan-50/60 dark:border-cyan-400/40 dark:bg-cyan-400/10" : "border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"}`}>
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <p className="truncate text-[12px] font-medium text-slate-900 dark:text-slate-100">{model.model_label}</p>
                        <p className="mt-0.5 font-mono text-[10px] text-slate-400">{model.model_id.slice(0, 12)} · {new Date(model.generated_at).toLocaleDateString()}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void removeModel(model)}
                        disabled={busy || deletingModelId !== null}
                        aria-label={`Delete ${model.model_label}`}
                        title={`Delete ${model.model_label}`}
                        className="grid h-7 w-7 shrink-0 place-items-center rounded-lg text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 disabled:opacity-40 dark:text-slate-500 dark:hover:bg-rose-400/10 dark:hover:text-rose-300"
                      >
                        {deletingModelId === model.model_id ? <LoaderCircle size={13} className="animate-spin" /> : <Trash2 size={13} />}
                      </button>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {Object.entries(model.parameters).slice(0, 4).map(([key, value]) => (
                        <span key={key} className="rounded-md bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-600 dark:text-slate-300">{chipText(key, value)}</span>
                      ))}
                    </div>
                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        threshold <span className="font-mono">{model.threshold.toFixed(3)}</span> · J <span className="font-mono">{model.calibration.youden_j.toFixed(3)}</span>
                      </span>
                      <button
                        type="button"
                        onClick={() => onSelectModel(model)}
                        className={`rounded-md px-2 py-1 text-[10px] font-medium transition ${active ? "bg-cyan-200 text-cyan-900 dark:bg-cyan-400/15 dark:text-cyan-200" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"}`}
                      >
                        {active ? "Selected" : "Use model"}
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          ) : (
            <div className="grid min-h-[180px] place-items-center rounded-xl border border-dashed border-slate-300 dark:border-slate-700 p-6 text-center">
              <p className="text-[12px] text-slate-500 dark:text-slate-400">
                {savedModelsError ?? (loading ? "Loading saved models…" : "Trained models are saved in AI_models and appear here.")}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function Message({ children, error = false }: { children: string; error?: boolean }) {
  const Icon = error ? AlertCircle : CheckCircle2;
  return (
    <div role={error ? "alert" : "status"} className={`flex items-center gap-2 rounded-xl border p-3 text-[12px] ${error ? "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/10 dark:text-rose-200" : "border-lime-200 bg-lime-50 text-lime-800 dark:border-lime-400/30 dark:bg-lime-400/10 dark:text-lime-200"}`}>
      <Icon size={15} />
      {children}
    </div>
  );
}
