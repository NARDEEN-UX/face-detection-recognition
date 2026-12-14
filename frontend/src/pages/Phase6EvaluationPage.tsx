import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Fingerprint,
  ListChecks,
  LoaderCircle,
  RefreshCw,
  Rows3,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { evaluateModel } from "../api/phase6Client";
import { getSavedModels } from "../api/phase5Client";
import { PageHeader } from "../components/ui/PageHeader";
import { Segmented } from "../components/ui/Segmented";
import type { EvaluationResult } from "../types/phase6";
import type { TrainedModel } from "../types/phase5";

type Tab = "overview" | "confusion" | "errors";

interface OpenCounts {
  knownTotal: number;
  unknownTotal: number;
  falseReject: number;
  falseAccept: number;
  trueAccept: number;
  trueReject: number;
  matrix: number[][];
  labels: string[];
}

const PARAM_LABELS: Record<string, string> = {
  n_estimators: "trees",
  max_depth: "depth",
  max_features: "features",
  min_samples_leaf: "min leaf",
  kernel: "kernel",
  C: "C",
  gamma: "gamma",
  degree: "degree",
  n_neighbors: "neighbors",
  weights: "weights",
  metric: "metric",
  p: "p",
  solver: "solver",
  max_iter: "iterations",
  shrinkage: "shrinkage",
};

function paramValue(key: string, value: string | number | null): string {
  if (value === null) return key === "max_features" ? "all" : "auto";
  if (key === "max_features") {
    if (value === "sqrt") return "√n";
    if (value === "log2") return "log₂";
  }
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
  return String(value);
}

function modelChips(model: TrainedModel | null): string[] {
  if (!model) return ["baseline", "PCA + 1-NN"];
  return Object.entries(model.parameters)
    .slice(0, 4)
    .map(([key, value]) => `${paramValue(key, value)} ${PARAM_LABELS[key] ?? key}`);
}

function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function sum(row: number[]): number {
  return row.reduce((total, value) => total + value, 0);
}

export function Phase6EvaluationPage() {
  const [savedModels, setSavedModels] = useState<TrainedModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [modelsReady, setModelsReady] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("overview");
  const [normalized, setNormalized] = useState(false);
  const requestId = useRef(0);

  const selectedModel = savedModels.find((model) => model.model_id === selectedModelId) ?? null;

  async function loadModels() {
    setModelsReady(false);
    setModelsError(null);
    try {
      const { models } = await getSavedModels();
      setSavedModels(models);
      setSelectedModelId(models[0]?.model_id ?? "");
    } catch (cause) {
      setModelsError(cause instanceof Error ? cause.message : "Could not load saved models.");
    } finally {
      setModelsReady(true);
    }
  }

  async function loadEvaluation(modelId: string | null, force = false) {
    const id = ++requestId.current;
    setLoading(true);
    setError(null);
    try {
      const next = await evaluateModel(modelId, force);
      if (id === requestId.current) setResult(next);
    } catch (cause) {
      if (id === requestId.current) {
        setResult(null);
        setError(cause instanceof Error ? cause.message : "Could not evaluate the selected model.");
      }
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }

  useEffect(() => {
    void loadModels();
  }, []);

  useEffect(() => {
    if (!modelsReady) return;
    void loadEvaluation(selectedModelId || null);
  }, [modelsReady, selectedModelId]);

  const openCounts = useMemo<OpenCounts | null>(() => {
    if (!result) return null;
    const labels = result.open_set.labels;
    const knownIndex = labels.indexOf("known");
    const unknownIndex = labels.indexOf("unknown");
    const matrix = result.open_set.confusion_matrix;
    const knownRow = matrix[knownIndex] ?? [];
    const unknownRow = matrix[unknownIndex] ?? [];
    const knownTotal = sum(knownRow);
    const unknownTotal = sum(unknownRow);
    const falseReject = knownRow[unknownIndex] ?? 0;
    const falseAccept = unknownRow[knownIndex] ?? 0;
    return {
      knownTotal,
      unknownTotal,
      falseReject,
      falseAccept,
      trueAccept: knownRow[knownIndex] ?? 0,
      trueReject: unknownRow[unknownIndex] ?? 0,
      matrix,
      labels,
    };
  }, [result]);

  const errorCounts = useMemo(() => {
    const counts = { all: 0, false_reject: 0, false_accept: 0, misclassified_known: 0 };
    for (const item of result?.errors ?? []) {
      counts.all += 1;
      if (item.error_type in counts) counts[item.error_type as keyof typeof counts] += 1;
    }
    return counts;
  }, [result]);

  return (
    <div className="mx-auto max-w-[1240px] space-y-5 px-5 py-7 md:px-7 md:py-8">
      <PageHeader
        title="Model evaluation"
        description="Held-out known identities measure classification. Separate unknown identities measure rejection; calibration identities never enter the final numbers."
        meta={result ? (
          <>
            <span className="chip">
              <ShieldCheck size={12} /> threshold <span className="font-mono">{result.threshold.toFixed(4)}</span>
            </span>
            <span className="chip">Youden J {result.calibration.youden_j.toFixed(3)}</span>
            <span className="chip">AUC {result.roc.auc.toFixed(3)}</span>
          </>
        ) : null}
        actions={
          <button
            type="button"
            onClick={() => void loadEvaluation(selectedModel?.model_id ?? null, true)}
            disabled={loading || !result}
            className="btn-secondary"
          >
            {loading ? <LoaderCircle size={14} className="animate-spin" /> : <RefreshCw size={14} />}
            Refresh
          </button>
        }
      />

      <section className="panel p-4">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
          <div className="min-w-0 flex-1">
            <label htmlFor="evaluation-model" className="label">Saved model</label>
            <select
              id="evaluation-model"
              value={selectedModelId}
              onChange={(event) => {
                setResult(null);
                setSelectedModelId(event.target.value);
              }}
              disabled={!modelsReady}
              className="input mt-1.5 max-w-xl"
            >
              <option value="">PCA + Euclidean 1-NN (baseline)</option>
              {savedModels.map((model) => (
                <option key={model.model_id} value={model.model_id}>
                  {model.model_label} · {modelChips(model).slice(0, 2).join(" · ")}
                </option>
              ))}
            </select>
            <p className="mt-2 text-[11px] text-slate-500 dark:text-slate-400">
              {!modelsReady
                ? "Loading saved models…"
                : modelsError
                  ? "Saved models are unavailable — the baseline is shown."
                  : savedModels.length
                    ? "Choose a saved classifier or keep the PCA + 1-NN baseline."
                    : "No saved classifiers found — the baseline is shown."}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 lg:max-w-[46%] lg:justify-end">
            {modelChips(selectedModel).map((chip) => (
              <span key={chip} className="chip">{chip}</span>
            ))}
            {selectedModel ? (
              <span className="chip font-mono text-[10px]" title={selectedModel.model_id}>
                {selectedModel.model_id.slice(0, 8)}
              </span>
            ) : null}
          </div>
        </div>
        {modelsError ? (
          <div role="alert" className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-200">
            <span>Saved model list failed: {modelsError}</span>
            <button type="button" onClick={() => void loadModels()} className="font-medium underline underline-offset-2">Retry</button>
          </div>
        ) : null}
      </section>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented
          label="Evaluation views"
          value={tab}
          onChange={setTab}
          options={[
            { value: "overview", label: "Overview", icon: <Rows3 size={14} /> },
            { value: "confusion", label: "Confusion", icon: <Fingerprint size={14} /> },
            { value: "errors", label: "Errors", icon: <ListChecks size={14} />, count: errorCounts.all },
          ]}
        />
        {result ? (
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            {result.closed_set.samples} known test · {result.sample_counts.unknown_evaluation} unknown evaluation faces
          </p>
        ) : null}
      </div>

      {error ? (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-[12px] text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/10 dark:text-rose-200">
          <span className="flex items-center gap-2"><AlertCircle size={15} />{error}</span>
          <button type="button" onClick={() => void loadEvaluation(selectedModel?.model_id ?? null)} className="font-medium underline underline-offset-2">
            Retry
          </button>
        </div>
      ) : null}

      {loading && !result ? <Skeleton /> : null}

      {!loading && !result && !error ? (
        <div className="panel grid min-h-[280px] place-items-center p-8 text-center">
          <div>
            <div className="mx-auto grid h-11 w-11 place-items-center rounded-xl bg-cyan-100 text-cyan-800 dark:bg-cyan-400/10 dark:text-cyan-200">
              <ShieldCheck size={20} />
            </div>
            <p className="mt-3 text-[13px] font-medium text-slate-900 dark:text-slate-100">Nothing to evaluate yet</p>
            <p className="mt-1 max-w-sm text-[12px] text-slate-500 dark:text-slate-400">Pick a model above, or retry if the backend was still starting.</p>
          </div>
        </div>
      ) : null}

      {result ? (
        <div className={loading ? "pointer-events-none opacity-60 transition-opacity" : "transition-opacity"}>
          {tab === "overview" ? <OverviewTab result={result} openCounts={openCounts} /> : null}
          {tab === "confusion" ? <ConfusionTab result={result} normalized={normalized} setNormalized={setNormalized} /> : null}
          {tab === "errors" ? <ErrorsTab result={result} counts={errorCounts} /> : null}

          <p className="mt-4 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            Threshold calibrated with out-of-fold known scores and {result.sample_counts.unknown_calibration} unknown calibration faces.
            Final evaluation uses {result.sample_counts.unknown_evaluation} unknown faces from held-out identities.
          </p>
        </div>
      ) : null}
    </div>
  );
}

function OverviewTab({ result, openCounts }: { result: EvaluationResult; openCounts: OpenCounts | null }) {
  const counts = openCounts;
  const rocData = result.roc.fpr.map((fpr, index) => ({ fpr, tpr: result.roc.tpr[index] }));

  return (
    <div className="space-y-4">
      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Metric
          label="Closed-set accuracy"
          value={percent(result.closed_set.accuracy)}
          detail={`${result.closed_set.correct} of ${result.closed_set.samples} known faces ranked correctly`}
          tone="accent"
        />
        <Metric
          label="False accept rate"
          value={percent(result.open_set.false_accept_rate)}
          detail={counts ? `${counts.falseAccept} of ${counts.unknownTotal} unknown faces accepted` : "Unknown faces accepted"}
          tone="danger"
        />
        <Metric
          label="False reject rate"
          value={percent(result.open_set.false_reject_rate)}
          detail={counts ? `${counts.falseReject} of ${counts.knownTotal} known faces rejected` : "Known faces rejected"}
          tone="warning"
        />
        <Metric
          label="ROC AUC"
          value={result.roc.auc.toFixed(3)}
          detail="How well the score separates known from unknown"
          tone="neutral"
        />
      </section>

      <section className="grid gap-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(300px,0.85fr)]">
        <div className="panel p-5">
          <div className="mb-1 flex items-start justify-between gap-3">
            <div>
              <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Known vs unknown ROC</h2>
              <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">True accept rate against false accept rate.</p>
            </div>
            <span className="chip">AUC {result.roc.auc.toFixed(3)}</span>
          </div>
          <div className="mt-3 h-[290px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocData} margin={{ top: 8, right: 12, bottom: 18, left: -10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: "var(--chart-axis)" }}
                  label={{ value: "False accept rate", position: "insideBottom", offset: -12, fontSize: 11, fill: "var(--chart-axis)" }}
                />
                <YAxis
                  type="number"
                  dataKey="tpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: "var(--chart-axis)" }}
                  label={{ value: "True accept rate", angle: -90, position: "insideLeft", fontSize: 11, fill: "var(--chart-axis)" }}
                />
                <Tooltip
                  contentStyle={{ background: "var(--chart-tooltip-bg)", border: "1px solid var(--chart-tooltip-border)", borderRadius: 10, color: "var(--chart-tooltip-text)", fontSize: 11 }}
                  formatter={(value) => Number(value).toFixed(3)}
                />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--chart-axis)" strokeDasharray="4 4" />
                <Line type="linear" dataKey="tpr" name="ROC" stroke="var(--chart-line)" strokeWidth={2.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel p-5">
          <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Calibration</h2>
          <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">Youden’s J operating point.</p>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <Cell label="Threshold" value={result.threshold.toFixed(4)} mono />
            <Cell label="Youden J" value={result.calibration.youden_j.toFixed(3)} mono />
          </div>
          <div className="mt-4 space-y-3">
            <Bar label="Known accepted (calibration)" value={result.calibration.known_true_accept_rate} display={percent(result.calibration.known_true_accept_rate)} />
            <Bar label="Unknown false accept (calibration)" value={result.calibration.unknown_false_accept_rate} display={percent(result.calibration.unknown_false_accept_rate)} tone="danger" />
          </div>
          <div className="mt-4 rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3 text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
            Calibration identities {result.calibration.unknown_calibration_identities.join(", ")}. Evaluation identities{" "}
            {result.calibration.unknown_evaluation_identities.join(", ")}.
          </div>
          <div className="mt-4 border-t border-slate-200 dark:border-slate-800 pt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            Lowering the threshold accepts more faces (higher FAR); raising it rejects more (higher FRR).
          </div>
        </div>
      </section>

      <section className="grid gap-4 xl:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
        <div className="panel p-5">
          <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Open-set confusion</h2>
          <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">Rows are actual; columns are predicted. Known is the positive class.</p>
          {counts ? (
            <div className="mt-4 grid grid-cols-2 gap-2">
              <ConfusionCell label="Known accepted" value={counts.trueAccept} tone="good" />
              <ConfusionCell label="Known rejected" value={counts.falseReject} tone="bad" />
              <ConfusionCell label="Unknown accepted" value={counts.falseAccept} tone="bad" />
              <ConfusionCell label="Unknown rejected" value={counts.trueReject} tone="good" />
            </div>
          ) : null}
          <div className="mt-4 grid grid-cols-2 gap-3">
            <Cell label="Known recall" value={percent(result.open_set.recall)} />
            <Cell label="Unknown specificity" value={percent(result.open_set.specificity)} />
            <Cell label="Precision" value={percent(result.open_set.precision)} />
            <Cell label="F1" value={result.open_set.f1.toFixed(3)} />
          </div>
        </div>

        <div className="panel p-5">
          <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">What these numbers mean</h2>
          <ul className="mt-3 space-y-2.5 text-[12px] leading-relaxed text-slate-600 dark:text-slate-300">
            <li className="flex gap-2"><CheckCircle2 size={15} className="mt-0.5 shrink-0 text-lime-700 dark:text-lime-300" /><span><strong className="font-medium text-slate-900 dark:text-slate-100">Closed-set accuracy</strong> only asks whether the top-1 identity is right when a known face is forced into the gallery. It ignores rejection.</span></li>
            <li className="flex gap-2"><XCircle size={15} className="mt-0.5 shrink-0 text-rose-600 dark:text-rose-300" /><span><strong className="font-medium text-slate-900 dark:text-slate-100">False accept</strong> is an unknown face admitted as a known identity. <strong className="font-medium text-slate-900 dark:text-slate-100">False reject</strong> is a known face turned away by the threshold.</span></li>
            <li className="flex gap-2"><ShieldCheck size={15} className="mt-0.5 shrink-0 text-cyan-700 dark:text-cyan-300" /><span>The threshold is one operating point. Lowering it accepts more faces (higher FAR); raising it rejects more (higher FRR).</span></li>
            <li className="flex gap-2"><Fingerprint size={15} className="mt-0.5 shrink-0 text-slate-500 dark:text-slate-400" /><span>Macro F1 for this model is <span className="font-mono">{result.closed_set.macro_f1.toFixed(3)}</span>; macro precision is <span className="font-mono">{result.closed_set.macro_precision.toFixed(3)}</span>.</span></li>
          </ul>
        </div>
      </section>
    </div>
  );
}

function ConfusionTab({ result, normalized, setNormalized }: { result: EvaluationResult; normalized: boolean; setNormalized: (value: boolean) => void }) {
  return (
    <div className="space-y-4">
      <section className="grid gap-3 sm:grid-cols-3">
        <Metric label="Macro precision" value={result.closed_set.macro_precision.toFixed(3)} detail="Mean per-identity precision" tone="neutral" />
        <Metric label="Macro recall" value={result.closed_set.macro_recall.toFixed(3)} detail="Mean per-identity recall" tone="neutral" />
        <Metric label="Macro F1" value={result.closed_set.macro_f1.toFixed(3)} detail="Harmonic mean of the two" tone="accent" />
      </section>

      <section className="panel p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-[13px] font-semibold text-slate-950 dark:text-white">Known identity confusion matrix</h2>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
              {result.closed_set.labels.length} identities · rows are actual, columns are predicted. {normalized ? "Each row sums to 100%." : "Cells show face counts."}
            </p>
          </div>
          <Segmented
            label="Matrix scale"
            value={normalized ? "normalized" : "counts"}
            onChange={(value) => setNormalized(value === "normalized")}
            options={[
              { value: "counts", label: "Counts" },
              { value: "normalized", label: "Normalized" },
            ]}
          />
        </div>
        <div className="mt-4">
          <ConfusionMatrix labels={result.closed_set.labels.map(String)} matrix={result.closed_set.confusion_matrix} normalized={normalized} />
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          <span>Hover a cell to highlight its row and column.</span>
          <span>Accuracy {percent(result.closed_set.accuracy)} · {result.closed_set.correct} / {result.closed_set.samples}</span>
        </div>
      </section>
    </div>
  );
}

function ErrorsTab({ result, counts }: { result: EvaluationResult; counts: { all: number; false_reject: number; false_accept: number; misclassified_known: number } }) {
  const [filter, setFilter] = useState<"all" | "false_reject" | "false_accept" | "misclassified_known">("all");
  const visible = result.errors.filter((item) => filter === "all" || item.error_type === filter);
  return (
    <div className="space-y-3">
      <Segmented
        label="Error type"
        value={filter}
        onChange={setFilter}
        options={[
          { value: "all", label: "All errors", count: counts.all },
          { value: "false_reject", label: "False reject", count: counts.false_reject },
          { value: "false_accept", label: "False accept", count: counts.false_accept },
          { value: "misclassified_known", label: "Misclassified", count: counts.misclassified_known },
        ]}
      />

      {visible.length ? (
        <ul className="divide-y divide-slate-200 dark:divide-slate-800 overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-panel">
          {visible.slice(0, 120).map((item) => {
            const correctIdentity = item.true_label === item.nearest_label;
            return (
              <li key={`${item.partition}-${item.sample_index}`} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 transition hover:bg-slate-50 dark:hover:bg-slate-800/60">
                <ErrorBadge type={item.error_type} />
                <div className="min-w-0 flex-1">
                  <p className="text-[12px] text-slate-800 dark:text-slate-200">
                    {item.error_type === "false_reject" && correctIdentity
                      ? <>Correct identity <strong className="font-medium">{item.true_label}</strong> was rejected by the threshold.</>
                      : item.error_type === "false_reject"
                        ? <>Actual <strong className="font-medium">{item.true_label}</strong> was rejected; nearest gallery identity was {item.nearest_label}.</>
                        : item.error_type === "false_accept"
                          ? <>Unknown face was accepted as identity <strong className="font-medium">{item.nearest_label}</strong>.</>
                          : <>Actual <strong className="font-medium">{item.true_label}</strong> was predicted as <strong className="font-medium">{item.nearest_label}</strong>.</>}
                  </p>
                  <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                    {item.partition} · sample #{item.sample_index}
                    {item.minimum_distance !== undefined ? ` · distance ${item.minimum_distance.toFixed(3)}` : ""}
                  </p>
                </div>
                {item.confidence !== undefined ? (
                  <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums"><span className="mr-1 text-[9px] uppercase tracking-wide text-slate-400">conf</span>{(item.confidence * 100).toFixed(1)}%</span>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : (
        <div className="panel grid min-h-[200px] place-items-center p-8 text-center">
          <div>
            <CheckCircle2 className="mx-auto text-lime-700 dark:text-lime-300" size={22} />
            <p className="mt-2 text-[13px] font-medium text-slate-900 dark:text-slate-100">No errors in this category</p>
            <p className="mt-1 text-[12px] text-slate-500 dark:text-slate-400">Try another filter or refresh the evaluation.</p>
          </div>
        </div>
      )}

      {visible.length > 120 ? (
        <p className="text-[11px] text-slate-500 dark:text-slate-400">Showing the first 120 of {visible.length} cases.</p>
      ) : null}
    </div>
  );
}

function ConfusionMatrix({ labels, matrix, normalized }: { labels: string[]; matrix: number[][]; normalized: boolean }) {
  const [hover, setHover] = useState<{ row: number; column: number } | null>(null);
  const maxima = Math.max(1, ...matrix.flat());
  return (
    <div className="overflow-auto rounded-xl border border-slate-200 dark:border-slate-800">
      <table className="border-separate border-spacing-0 text-center text-[10px]" onMouseLeave={() => setHover(null)}>
        <thead>
          <tr>
            <th className="sticky left-0 top-0 z-20 min-w-[92px] border-b border-r border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-2 py-1.5 text-left text-[10px] font-medium text-slate-500 dark:text-slate-400">
              actual ↓ / predicted →
            </th>
            {labels.map((label) => (
              <th
                key={`column-${label}`}
                className={`sticky top-0 z-10 min-w-[24px] border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-0.5 py-1.5 font-mono text-[9px] font-medium ${
                  hover?.column === labels.indexOf(label) ? "text-slate-950 dark:text-white" : "text-slate-500 dark:text-slate-400"
                }`}
              >
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => {
            const rowTotal = sum(row);
            return (
              <tr key={`row-${labels[rowIndex]}`}>
                <th
                  className={`sticky left-0 z-10 border-b border-r border-slate-100 dark:border-slate-800 bg-white dark:bg-slate-900 px-2 py-1 text-left font-mono text-[9px] font-medium ${
                    hover?.row === rowIndex ? "text-slate-950 dark:text-white" : "text-slate-500 dark:text-slate-400"
                  }`}
                >
                  {labels[rowIndex]}
                </th>
                {row.map((count, columnIndex) => {
                  const ratio = normalized ? (rowTotal ? count / rowTotal : 0) : count / maxima;
                  const intensity = count === 0 ? 0 : 0.12 + 0.78 * ratio;
                  const active = hover && (hover.row === rowIndex || hover.column === columnIndex);
                  return (
                    <td
                      key={`${rowIndex}-${columnIndex}`}
                      title={`Actual ${labels[rowIndex]}, predicted ${labels[columnIndex]}: ${count}${normalized && rowTotal ? ` (${percent(count / rowTotal)})` : ""}`}
                      onMouseEnter={() => setHover({ row: rowIndex, column: columnIndex })}
                      className={`min-w-[24px] border-b border-slate-100 dark:border-slate-800 px-0.5 py-0.5 font-mono text-[9px] tabular-nums transition ${
                        active ? "ring-1 ring-inset ring-cyan-600 dark:ring-cyan-300" : ""
                      } ${count === 0 ? "text-slate-300 dark:text-slate-600" : intensity > 0.55 ? "text-white dark:text-slate-950" : "text-slate-900 dark:text-slate-100"}`}
                      style={{ backgroundColor: count === 0 ? "var(--surface-sunken)" : `rgba(var(--matrix-rgb), ${intensity})` }}
                    >
                      {normalized ? (count ? percent(count / Math.max(1, rowTotal), 0) : "·") : count}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Metric({ label, value, detail, tone }: { label: string; value: string; detail: string; tone: "accent" | "danger" | "warning" | "neutral" }) {
  const toneClass = tone === "danger"
    ? "text-rose-700 dark:text-rose-300"
    : tone === "warning"
      ? "text-amber-700 dark:text-amber-300"
      : tone === "accent"
        ? "text-cyan-800 dark:text-cyan-300"
        : "text-slate-950 dark:text-white";
  return (
    <div className="stat">
      <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</p>
      <p className={`mt-1 text-[24px] font-semibold tracking-tight tabular-nums ${toneClass}`}>{value}</p>
      <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{detail}</p>
    </div>
  );
}

function Cell({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-2.5">
      <p className="text-[10px] text-slate-500 dark:text-slate-400">{label}</p>
      <p className={`mt-0.5 text-[13px] font-semibold text-slate-950 dark:text-white tabular-nums ${mono ? "font-mono" : ""}`}>{value}</p>
    </div>
  );
}

function Bar({ label, value, display, tone = "accent" }: { label: string; value: number; display: string; tone?: "accent" | "danger" }) {
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="text-slate-600 dark:text-slate-300">{label}</span>
        <span className="font-mono text-slate-800 dark:text-slate-200">{display}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
        <div className={`h-full rounded-full ${tone === "danger" ? "bg-rose-500 dark:bg-rose-400" : "bg-cyan-600 dark:bg-cyan-300"}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
    </div>
  );
}

function ConfusionCell({ label, value, tone }: { label: string; value: number; tone: "good" | "bad" }) {
  return (
    <div className={`rounded-xl border p-3 ${tone === "good" ? "border-lime-200 bg-lime-50/70 dark:border-lime-400/30 dark:bg-lime-400/10" : "border-rose-200 bg-rose-50/70 dark:border-rose-400/30 dark:bg-rose-400/10"}`}>
      <p className="text-[10px] text-slate-600 dark:text-slate-300">{label}</p>
      <p className={`mt-1 text-xl font-semibold tabular-nums ${tone === "good" ? "text-lime-800 dark:text-lime-200" : "text-rose-700 dark:text-rose-200"}`}>{value}</p>
    </div>
  );
}

function ErrorBadge({ type }: { type: string }) {
  const config = type === "false_accept"
    ? { label: "False accept", className: "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/10 dark:text-rose-200" }
    : type === "false_reject"
      ? { label: "False reject", className: "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-200" }
      : { label: "Misclassified", className: "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-300" };
  return <span className={`inline-flex w-[88px] shrink-0 items-center justify-center rounded-md border px-2 py-0.5 text-[10px] font-medium ${config.className}`}>{config.label}</span>;
}

function Skeleton() {
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {[0, 1, 2, 3].map((index) => (
          <div key={index} className="stat animate-pulse">
            <div className="h-2.5 w-24 rounded bg-slate-200 dark:bg-slate-800" />
            <div className="mt-3 h-7 w-20 rounded bg-slate-200 dark:bg-slate-800" />
            <div className="mt-2 h-2.5 w-32 rounded bg-slate-100 dark:bg-slate-800" />
          </div>
        ))}
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="panel h-[360px] animate-pulse" />
        <div className="panel h-[360px] animate-pulse" />
      </div>
    </div>
  );
}
