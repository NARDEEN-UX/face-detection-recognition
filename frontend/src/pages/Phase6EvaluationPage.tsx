import { useEffect, useState } from "react";
import { AlertCircle, LoaderCircle, RefreshCw } from "lucide-react";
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
import type { AppView } from "../components/Sidebar";
import type { EvaluationResult } from "../types/phase6";
import type { TrainedModel } from "../types/phase5";

export function Phase6EvaluationPage({
  selectedModel,
  onNavigate,
}: {
  selectedModel: TrainedModel | null;
  onNavigate: (view: AppView) => void;
}) {
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadEvaluation(modelId: string, force = false) {
    setLoading(true);
    setError(null);
    try {
      setResult(await evaluateModel(modelId, force));
    } catch (cause) {
      setResult(null);
      setError(cause instanceof Error ? cause.message : "Could not evaluate the selected model.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!selectedModel) {
      setResult(null);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    evaluateModel(selectedModel.model_id)
      .then((evaluation) => { if (active) setResult(evaluation); })
      .catch((cause: unknown) => {
        if (active) {
          setResult(null);
          setError(cause instanceof Error ? cause.message : "Could not evaluate the selected model.");
        }
      })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [selectedModel?.model_id]);

  return (
    <div className="mx-auto max-w-[1500px] space-y-5 p-5 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.2em] text-rose-600 dark:text-rose-300">Phase 6 · Evaluate the selected model</p>
          <h2 className="text-3xl font-black tracking-tight text-slate-950 dark:text-white">Evaluation & ROC</h2>
          <p className="mt-2 max-w-3xl text-sm text-slate-500 dark:text-slate-400">
            Held-out known identities measure identity classification. Separate unknown identities measure rejection; calibration identities are excluded from final evaluation.
          </p>
        </div>
        {selectedModel && result ? (
          <button
            type="button"
            onClick={() => void loadEvaluation(selectedModel.model_id, true)}
            disabled={loading}
            className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-xs font-bold text-slate-600 disabled:opacity-50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
          >
            {loading ? <LoaderCircle size={14} className="animate-spin" /> : <RefreshCw size={14} />}
            Refresh evaluation
          </button>
        ) : null}
      </header>

      {!selectedModel ? (
        <section className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center dark:border-slate-700 dark:bg-slate-900">
          <p className="text-sm font-bold text-slate-900 dark:text-white">Train or select one model first</p>
          <p className="mx-auto mt-2 max-w-lg text-xs leading-relaxed text-slate-500 dark:text-slate-400">Phase 6 evaluates the active saved model only. Choose a classifier and its parameters in Phase 5, then return here to inspect its plots.</p>
          <button onClick={() => onNavigate("phase5")} className="mt-4 rounded-xl bg-violet-600 px-4 py-2.5 text-xs font-bold text-white dark:bg-violet-400 dark:text-slate-950">Open Phase 5 model studio</button>
        </section>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="min-w-0">
              <p className="text-xs font-bold text-slate-900 dark:text-white">{selectedModel.model_label}</p>
              <p className="mt-1 truncate font-mono text-[10px] text-slate-400">Model {selectedModel.model_id}</p>
            </div>
            <div className="text-right">
              <p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">Acceptance threshold</p>
              <p className="font-mono text-sm font-bold text-slate-900 dark:text-white">{result?.threshold.toFixed(4) ?? selectedModel.threshold.toFixed(4)}</p>
            </div>
          </div>

          {error ? (
            <div role="alert" className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-400/20 dark:bg-rose-400/5 dark:text-rose-300">
              <AlertCircle size={15} />{error}
            </div>
          ) : null}

          {loading && !result ? (
            <div className="grid min-h-64 place-items-center rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-500"><LoaderCircle size={16} className="animate-spin" /> Evaluating held-out faces…</div>
            </div>
          ) : null}

          {result ? (
            <>
              <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                <Metric label="Closed-set accuracy" value={percent(result.closed_set.accuracy)} detail={`${result.closed_set.correct} / ${result.closed_set.samples} known faces`} />
                <Metric label="Open-set accuracy" value={percent(result.open_set.accuracy)} detail={`${result.sample_counts.known_test + result.sample_counts.unknown_evaluation} known / unknown faces`} />
                <Metric label="ROC AUC" value={result.roc.auc.toFixed(3)} detail="Higher score means more likely known" />
                <Metric label="Unknown rejection" value={percent(result.open_set.specificity)} detail={`${percent(result.open_set.false_accept_rate)} false accepts`} />
              </section>

              <section className="grid gap-4 xl:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <div className="mb-4">
                    <h3 className="text-sm font-bold text-slate-900 dark:text-white">Known vs unknown ROC</h3>
                    <p className="mt-1 text-[11px] text-slate-400">AUC {result.roc.auc.toFixed(4)} · selected model’s maximum class probability</p>
                  </div>
                  <div className="h-[300px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={result.roc.fpr.map((fpr, index) => ({ fpr, tpr: result.roc.tpr[index] }))} margin={{ top: 8, right: 16, bottom: 8, left: -12 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                        <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 10, fill: "var(--chart-axis)" }} label={{ value: "False accept rate", position: "insideBottom", offset: -3, fontSize: 10, fill: "var(--chart-axis)" }} />
                        <YAxis type="number" dataKey="tpr" domain={[0, 1]} tick={{ fontSize: 10, fill: "var(--chart-axis)" }} label={{ value: "True accept rate", angle: -90, position: "insideLeft", fontSize: 10, fill: "var(--chart-axis)" }} />
                        <Tooltip contentStyle={{ background: "var(--chart-tooltip-bg)", border: "1px solid var(--chart-tooltip-border)", borderRadius: 12, color: "var(--chart-tooltip-text)", fontSize: 11 }} formatter={(value) => Number(value).toFixed(3)} />
                        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--chart-axis)" strokeDasharray="4 4" />
                        <Line type="linear" dataKey="tpr" name="ROC" stroke="#fb7185" strokeWidth={2.5} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <div className="mb-4">
                    <h3 className="text-sm font-bold text-slate-900 dark:text-white">Open-set confusion</h3>
                    <p className="mt-1 text-[11px] text-slate-400">Rows: actual · columns: predicted · known is positive</p>
                  </div>
                  <ConfusionMatrix labels={result.open_set.labels} matrix={result.open_set.confusion_matrix} />
                  <div className="mt-4 grid grid-cols-2 gap-3">
                    <SmallMetric label="Known recall" value={percent(result.open_set.recall)} />
                    <SmallMetric label="False reject rate" value={percent(result.open_set.false_reject_rate)} />
                    <SmallMetric label="Unknown specificity" value={percent(result.open_set.specificity)} />
                    <SmallMetric label="False accept rate" value={percent(result.open_set.false_accept_rate)} />
                  </div>
                </div>
              </section>

              <section className="grid gap-4 xl:grid-cols-[minmax(0,1.3fr)_minmax(280px,0.7fr)]">
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <div className="mb-3">
                    <h3 className="text-sm font-bold text-slate-900 dark:text-white">Known identity confusion matrix</h3>
                    <p className="mt-1 text-[11px] text-slate-400">Actual identities are rows; predictions are columns.</p>
                  </div>
                  <div className="max-h-[520px] overflow-auto">
                    <ConfusionMatrix labels={result.closed_set.labels.map(String)} matrix={result.closed_set.confusion_matrix} />
                  </div>
                  <p className="mt-3 text-[10px] text-slate-400">Closed-set accuracy {percent(result.closed_set.accuracy)} · macro F1 {result.closed_set.macro_f1.toFixed(3)}</p>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">Misclassified and rejected faces</h3>
                  <p className="mb-3 mt-1 text-[11px] text-slate-400">{result.errors.length} error cases · confidence-ranked</p>
                  <div className="max-h-[500px] space-y-2 overflow-auto">
                    {result.errors.length ? result.errors.slice(0, 40).map((item) => (
                      <div key={`${item.partition}-${item.sample_index}`} className="rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[10px] font-bold uppercase text-rose-600 dark:text-rose-300">{item.error_type.replace(/_/g, " ")}</span>
                          <span className="font-mono text-[9px] text-slate-400">{item.partition} · #{item.sample_index}</span>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">Actual {item.true_label} · nearest {item.nearest_label}</p>
                        <p className="mt-1 font-mono text-[10px] text-slate-400">Confidence {item.confidence?.toFixed(3) ?? "—"}</p>
                      </div>
                    )) : <p className="rounded-xl bg-lime-50 p-4 text-xs text-lime-700 dark:bg-lime-400/5 dark:text-lime-300">No evaluation errors at this threshold.</p>}
                  </div>
                </div>
              </section>

              <p className="text-[10px] leading-relaxed text-slate-400">
                Threshold calibrated with out-of-fold known training scores and {result.sample_counts.unknown_calibration} unknown calibration faces (Youden’s J {result.calibration.youden_j.toFixed(3)}). Final open-set evaluation uses {result.sample_counts.unknown_evaluation} unknown faces from held-out identities.
              </p>
            </>
          ) : null}
        </>
      )}
    </div>
  );
}

function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function Metric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-2 text-2xl font-black text-slate-950 dark:text-white">{value}</p><p className="mt-1 text-[10px] text-slate-400">{detail}</p></div>;
}

function SmallMetric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-950"><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">{label}</p><p className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">{value}</p></div>;
}

function ConfusionMatrix({ labels, matrix }: { labels: Array<string | number>; matrix: number[][] }) {
  const maximum = Math.max(1, ...matrix.flat());
  return (
    <div className="overflow-auto">
      <table className="border-separate border-spacing-1 text-center text-[9px]">
        <thead>
          <tr>
            <th className="sticky left-0 bg-white px-2 py-1 text-slate-400 dark:bg-slate-900">Actual ↓ / Predicted →</th>
            {labels.map((label) => <th key={`column-${label}`} className="min-w-7 px-1 py-1 font-mono text-slate-400">{label}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => (
            <tr key={`row-${labels[rowIndex]}`}>
              <th className="sticky left-0 bg-white px-2 py-1 text-left font-semibold text-slate-500 dark:bg-slate-900">{labels[rowIndex]}</th>
              {row.map((count, columnIndex) => (
                <td
                  key={`${rowIndex}-${columnIndex}`}
                  title={`Actual ${labels[rowIndex]}, predicted ${labels[columnIndex]}: ${count}`}
                  className="min-w-7 rounded px-1.5 py-1 font-mono"
                  style={{
                    backgroundColor: count ? `rgba(34, 211, 238, ${0.12 + 0.72 * count / maximum})` : "var(--chart-grid)",
                    color: count / maximum > 0.52 ? "#082f49" : "var(--chart-axis)",
                  }}
                >
                  {count}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
