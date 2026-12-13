import { useEffect, useState } from "react";
import { getHealth, getSummary } from "./api/phase1Client";
import { Sidebar, type AppView } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { OverviewPage } from "./pages/OverviewPage";
import { Phase1DetectionPage } from "./pages/Phase1DetectionPage";
import { Phase4RecognitionPage } from "./pages/Phase4RecognitionPage";
import { Phase2PreprocessingPage } from "./pages/Phase2PreprocessingPage";
import { Phase3PcaPage } from "./pages/Phase3PcaPage";
import { Phase5ModelPage } from "./pages/Phase5ModelPage";
import { Phase6EvaluationPage } from "./pages/Phase6EvaluationPage";
import { UpcomingPhasePage } from "./pages/UpcomingPhasePage";
import { StudioInputContext } from "./context/studioInputContext";
import type { DatasetSummary, HealthResponse } from "./types/phase1";
import type { TrainedModel } from "./types/phase5";

function readSelectedModel(): TrainedModel | null {
  try {
    const saved = localStorage.getItem("cv-studio-selected-model");
    return saved ? JSON.parse(saved) as TrainedModel : null;
  } catch {
    return null;
  }
}

export default function App() {
  const [view, setView] = useState<AppView>("overview");
  const [dark, setDark] = useState(() => localStorage.getItem("cv-studio-theme") !== "light");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [studioFile, setStudioFile] = useState<File | null>(null);
  const [artifactId, setArtifactId] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<TrainedModel | null>(readSelectedModel);

  async function refreshConnection() {
    const started = performance.now();
    try {
      const [healthResponse, summaryResponse] = await Promise.all([getHealth(), getSummary()]);
      setHealth(healthResponse); setSummary(summaryResponse); setLatency(Math.round(performance.now() - started));
    } catch { setHealth(null); setLatency(null); }
  }

  useEffect(() => { void refreshConnection(); const timer = window.setInterval(() => void refreshConnection(), 15000); return () => window.clearInterval(timer); }, []);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    localStorage.setItem("cv-studio-theme", dark ? "dark" : "light");
  }, [dark]);
  useEffect(() => {
    if (selectedModel) localStorage.setItem("cv-studio-selected-model", JSON.stringify(selectedModel));
    else localStorage.removeItem("cv-studio-selected-model");
  }, [selectedModel]);

  const page = view === "overview"
    ? <OverviewPage summary={summary} onNavigate={setView} />
    : view === "phase1"
      ? <Phase1DetectionPage summary={summary} backendOnline={health?.status === "ok" && health.dataset_accessible} />
      : view === "phase2"
        ? <Phase2PreprocessingPage onPipelineChanged={() => setSelectedModel(null)} />
        : view === "phase3"
        ? <Phase3PcaPage onPipelineChanged={() => setSelectedModel(null)} />
          : view === "phase4"
              ? <Phase4RecognitionPage selectedModel={selectedModel} onSelectModel={setSelectedModel} />
              : view === "phase5"
                ? <Phase5ModelPage selectedModel={selectedModel} onSelectModel={setSelectedModel} />
                : view === "phase6"
                  ? <Phase6EvaluationPage />
                  : <UpcomingPhasePage view={view} onNavigate={setView} />;
  return <StudioInputContext.Provider value={{ file: studioFile, setFile: setStudioFile, artifactId, setArtifactId }}><div className="min-h-screen bg-slate-50 text-slate-950 transition-colors dark:bg-canvas dark:text-white"><div className="flex min-h-screen"><Sidebar view={view} onNavigate={setView} /><div className="min-w-0 flex-1"><TopBar view={view} health={health} summary={summary} latency={latency} dark={dark} onToggleTheme={() => setDark((value) => !value)} onRetry={() => void refreshConnection()} /><div className="border-b border-slate-200 bg-white px-5 py-3 dark:border-slate-800 dark:bg-slate-950 lg:hidden"><select value={view} onChange={(event) => setView(event.target.value as AppView)} className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-bold text-slate-700 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200"><option value="overview">Overview</option><option value="phase1">Phase 1 · Face Detection</option><option value="phase2">Phase 2 · Preprocessing & Split</option><option value="phase3">Phase 3 · PCA / Eigenfaces</option><option value="phase4">Recognition + Detection</option><option value="phase5">Live Training</option><option value="phase6">Model Evaluation</option></select></div><main>{page}</main></div></div></div></StudioInputContext.Provider>;
}
