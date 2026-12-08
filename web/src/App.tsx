import { useEffect, useRef, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider, useIsFetching, useQuery } from "@tanstack/react-query";
import { useLiveSync } from "@/hooks/useLiveSync";
import { api } from "@/lib/api";
import { BASE_PATH } from "@/lib/basePath";
import { AppShell } from "@/components/AppShell";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { RunsPage } from "@/pages/RunsPage";
import { MetricsPage } from "@/pages/MetricsPage";
import { RolloutsPage } from "@/pages/RolloutsPage";
import { TimelinePage } from "@/pages/TimelinePage";
import { FleetPage } from "@/pages/FleetPage";
import { LogsPage } from "@/pages/LogsPage";

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 5000, refetchOnWindowFocus: false } },
});

function Workbench() {
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem("venus-insight-theme");
    return saved ? saved === "dark" : true;
  });
  const [activeRunId, setActiveRunId] = useState<string>(() => localStorage.getItem("venus-insight-active-run") || "");
  const [compareRunIds, setCompareRunIds] = useState<string[]>([]);
  const compareInitRef = useRef(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("venus-insight-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    if (activeRunId) localStorage.setItem("venus-insight-active-run", activeRunId);
  }, [activeRunId]);

  const live = useLiveSync(activeRunId);
  const isFetching = useIsFetching() > 0;

  const runsQuery = useQuery({
    queryKey: ["runs"],
    queryFn: api.listRuns,
    refetchInterval: live.liveEnabled ? 30000 : false,
  });

  const runs = runsQuery.data || [];

  useEffect(() => {
    if (runs.length > 0 && (!activeRunId || !runs.some((r) => r.run_id === activeRunId))) {
      setActiveRunId(runs[0].run_id);
    }
    if (runs.length > 0 && !compareInitRef.current) {
      compareInitRef.current = true;
      const liveRuns = runs.filter((r) => r.is_live).map((r) => r.run_id);
      if (liveRuns.length > 0) {
        setCompareRunIds(liveRuns.slice(0, 4));
      } else {
        const defaultIds = runs.slice(0, Math.min(3, runs.length)).map((r) => r.run_id);
        setCompareRunIds(defaultIds);
      }
    }
  }, [runs, activeRunId]);

  function toggleCompare(rid: string) {
    setCompareRunIds((prev) => (prev.includes(rid) ? prev.filter((x) => x !== rid) : [...prev, rid]));
  }

  return (
    <AppShell
      runs={runs}
      activeRunId={activeRunId}
      compareRunIds={compareRunIds}
      onSelectRun={setActiveRunId}
      dark={dark}
      onToggleDark={() => setDark((v) => !v)}
      liveEnabled={live.liveEnabled}
      liveStatus={live.status}
      liveRunDetected={live.liveRunDetected}
      lastUpdateAt={live.lastUpdateAt}
      updateCount={live.updateCount}
      isFetching={isFetching}
      onToggleLive={live.toggleLive}
      onRefreshNow={live.refreshNow}
    >
      <ErrorBoundary>
          <Routes>
        <Route
          path="/"
          element={
            <RunsPage
              runs={runs}
              activeRunId={activeRunId}
              compareRunIds={compareRunIds}
              onSelectRun={setActiveRunId}
              onToggleCompare={toggleCompare}
              onSetCompareRuns={setCompareRunIds}
              onRefresh={() => runsQuery.refetch()}
            />
          }
        />
        <Route
          path="/metrics"
          element={
            <MetricsPage
              runs={runs}
              activeRunId={activeRunId}
              compareRunIds={compareRunIds}
              onToggleCompare={toggleCompare}
              onSetCompareRuns={setCompareRunIds}
              dark={dark}
            />
          }
        />
        <Route path="/rollouts" element={<RolloutsPage activeRunId={activeRunId} onSelectRun={setActiveRunId} />} />
        <Route
          path="/timeline"
          element={<TimelinePage runs={runs} activeRunId={activeRunId} onSelectRun={setActiveRunId} dark={dark} />}
        />
        <Route path="/fleet" element={<FleetPage activeRunId={activeRunId} />} />
        <Route path="/logs" element={<LogsPage activeRunId={activeRunId} />} />
      </Routes>
        </ErrorBoundary>
    </AppShell>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter basename={BASE_PATH || undefined}>
        <Workbench />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
