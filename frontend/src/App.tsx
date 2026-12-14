import { useCallback, useEffect, useState } from "react";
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

const VIEWS: AppView[] = ["overview", "phase1", "phase2", "phase3", "phase4", "phase5", "phase6"];

function viewFromHash(): AppView {
  const raw = window.location.hash.replace(/^#\/?/, "");
  return VIEWS.includes(raw as AppView) ? (raw as AppView) : "overview";
}

function readSelectedModel(): TrainedModel | null {
  try {
    const saved = localStorage.getItem("cv-studio-selected-model");
    return saved ? (JSON.parse(saved) as TrainedModel) : null;
  } catch {
    return null;
  }
}

function readPreferredTheme(): boolean {
  try {
    return localStorage.getItem("cv-studio-theme") === "dark";
  } catch {
    return false;
  }
}

export default function App() {
  const [view, setView] = useState<AppView>(viewFromHash);
  const [dark, setDark] = useState(readPreferredTheme);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [studioFile, setStudioFile] = useState<File | null>(null);
  const [artifactId, setArtifactId] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<TrainedModel | null>(readSelectedModel);

  const navigate = useCallback((next: AppView) => {
    if (window.location.hash !== `#/${next}`) window.location.hash = `/${next}`;
    setView(next);
  }, []);

  async function refreshConnection() {
    const started = performance.now();
    try {
      const [healthResponse, summaryResponse] = await Promise.all([getHealth(), getSummary()]);
      setHealth(healthResponse);
      setSummary(summaryResponse);
      setLatency(Math.round(performance.now() - started));
    } catch {
      setHealth(null);
      setLatency(null);
    }
  }

  useEffect(() => {
    void refreshConnection();
    const timer = window.setInterval(() => void refreshConnection(), 15000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHashChange);
    if (!window.location.hash) window.location.hash = "/overview";
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    try {
      localStorage.setItem("cv-studio-theme", dark ? "dark" : "light");
    } catch {
      // Storage can be unavailable in private windows; the toggle still works.
    }
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", dark ? "#17100D" : "#E4F2F6");
  }, [dark]);

  useEffect(() => {
    if (selectedModel) localStorage.setItem("cv-studio-selected-model", JSON.stringify(selectedModel));
    else localStorage.removeItem("cv-studio-selected-model");
  }, [selectedModel]);

  const page = view === "overview"
    ? <OverviewPage summary={summary} onNavigate={navigate} />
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
                : <UpcomingPhasePage view={view} onNavigate={navigate} />;

  return (
    <StudioInputContext.Provider value={{ file: studioFile, setFile: setStudioFile, artifactId, setArtifactId }}>
      <div className="min-h-screen text-slate-950 dark:text-white">
        <div className="flex min-h-screen">
          <Sidebar view={view} onNavigate={navigate} />
          <div className="flex min-w-0 flex-1 flex-col">
            <TopBar
              view={view}
              health={health}
              summary={summary}
              latency={latency}
              dark={dark}
              onToggleTheme={() => setDark((value) => !value)}
              onRetry={() => void refreshConnection()}
              onNavigate={navigate}
            />
            <main className="flex-1">{page}</main>
          </div>
        </div>
      </div>
    </StudioInputContext.Provider>
  );
}
