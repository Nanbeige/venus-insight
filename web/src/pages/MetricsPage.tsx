import { useCallback, useEffect, useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Download, Eye, Pin, X } from "lucide-react";
import { api, colorForRun, type MetricCatalogEntry, type RunSummary } from "@/lib/api";
import { Checkbox } from "@/components/Checkbox";
import { SearchInput } from "@/components/SearchInput";
import { UPlotChart, type ChartSeriesInput } from "@/components/UPlotChart";

interface MetricsPageProps {
  runs: RunSummary[];
  activeRunId: string;
  compareRunIds: string[];
  onToggleCompare: (runId: string) => void;
  onSetCompareRuns: (runIds: string[]) => void;
  dark: boolean;
}

export function MetricsPage({
  runs,
  activeRunId,
  compareRunIds,
  onToggleCompare,
  onSetCompareRuns,
  dark,
}: MetricsPageProps) {
  const [search, setSearch] = useState("");
  const [selectedFamily, setSelectedFamily] = useState<string>("all");
  const [xMode, setXMode] = useState<"step" | "time">("step");
  const [smooth, setSmooth] = useState<number>(0);
  const [cols, setCols] = useState<"auto" | 2 | 3>("auto");
  const [pinnedMetrics, setPinnedMetrics] = useState<string[]>([]);
  const [collapsedFamilies, setCollapsedFamilies] = useState<Record<string, boolean>>({});
  const [hoveredRunId, setHoveredRunId] = useState<string | null>(null);
  const [focusedRunId, setFocusedRunId] = useState<string | null>(null);

  // Strictly respect user's checked runs (never force-inject activeRunId!)
  const targetRunIds = useMemo(() => {
    const valid = new Set(runs.map((r) => r.run_id));
    return compareRunIds.filter((id) => valid.has(id));
  }, [compareRunIds, runs]);

  // Clear focus if that run was unchecked
  useEffect(() => {
    if (focusedRunId && !targetRunIds.includes(focusedRunId)) {
      setFocusedRunId(null);
    }
  }, [focusedRunId, targetRunIds]);

  // Esc clears locked curve focus
  useEffect(() => {
    if (!focusedRunId) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFocusedRunId(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [focusedRunId]);

  const liveRuns = useMemo(() => runs.filter((r) => r.is_live), [runs]);

  // Merged union catalog across ALL checked runs
  const catalogQuery = useQuery({
    queryKey: ["metric-catalog", targetRunIds.join(",")],
    queryFn: () =>
      targetRunIds.length === 1 ? api.metricCatalog(targetRunIds[0]) : api.metricCatalogMulti(targetRunIds),
    enabled: targetRunIds.length > 0,
    placeholderData: keepPreviousData,
  });

  const filteredMetrics = useMemo(() => {
    const all = catalogQuery.data?.metrics || [];
    const q = search.trim().toLowerCase();
    return all.filter((m) => {
      if (selectedFamily !== "all" && m.family !== selectedFamily) return false;
      if (q && !m.name.toLowerCase().includes(q) && !m.family_label.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [catalogQuery.data, selectedFamily, search]);

  // Fetch up to 64 metrics (pinned first)
  const metricNamesToFetch = useMemo(() => {
    const set = new Set<string>(pinnedMetrics);
    for (const m of filteredMetrics) {
      if (set.size >= 64) break;
      set.add(m.name);
    }
    return Array.from(set);
  }, [filteredMetrics, pinnedMetrics]);

  const compareQuery = useQuery({
    queryKey: ["metrics-compare", targetRunIds.join(","), metricNamesToFetch.join(","), smooth],
    queryFn: () => api.compareMetrics(targetRunIds, metricNamesToFetch, smooth, 600),
    enabled: targetRunIds.length > 0 && metricNamesToFetch.length > 0,
    placeholderData: keepPreviousData,
  });

  const groupedByFamily = useMemo(() => {
    const famOrder = new Map((catalogQuery.data?.families || []).map((f, i) => [f.id, i]));
    const groups = new Map<string, { id: string; label: string; items: MetricCatalogEntry[] }>();
    for (const m of filteredMetrics) {
      let g = groups.get(m.family);
      if (!g) {
        g = { id: m.family, label: m.family_label, items: [] };
        groups.set(m.family, g);
      }
      g.items.push(m);
    }
    return Array.from(groups.values()).sort((a, b) => (famOrder.get(a.id) ?? 99) - (famOrder.get(b.id) ?? 99));
  }, [filteredMetrics, catalogQuery.data]);

  const togglePinMetric = useCallback((name: string) => {
    setPinnedMetrics((prev) => (prev.includes(name) ? prev.filter((x) => x !== name) : [name, ...prev]));
  }, []);

  // Pre-build memoized series arrays per metric so React.memo on UPlotChart hits on unrelated renders
  const seriesByMetric = useMemo(() => {
    const map = new Map<string, ChartSeriesInput[]>();
    const runMeta = targetRunIds.map((rid) => {
      const idx = runs.findIndex((r) => r.run_id === rid);
      const r = runs[idx];
      return {
        runId: rid,
        label: r?.display_name || rid,
        color: r ? colorForRun(r, idx) : "#3b82f6",
        isLive: Boolean(r?.is_live),
      };
    });
    // Align every metric of the same run to a single consistent start timestamp in Minutes mode
    const runOriginTs = new Map<string, number>();
    if (xMode === "time" && compareQuery.data?.runs) {
      for (const rm of runMeta) {
        const smap = compareQuery.data.runs[rm.runId];
        if (!smap) continue;
        let minTs = Infinity;
        for (const s of Object.values(smap)) {
          if (s?.ts && s.ts.length > 0) {
            for (let i = 0; i < s.ts.length; i++) {
              const t = s.ts[i];
              if (Number.isFinite(t) && t < minTs) {
                minTs = t;
                break;
              }
            }
          }
        }
        if (Number.isFinite(minTs)) {
          runOriginTs.set(rm.runId, minTs);
        }
      }
    }
    for (const metricName of metricNamesToFetch) {
      map.set(
        metricName,
        runMeta.map((rm) => {
          const data = compareQuery.data?.runs?.[rm.runId]?.[metricName];
          return {
            runId: rm.runId,
            label: rm.label,
            color: rm.color,
            isLive: rm.isLive,
            x: xMode === "time" ? data?.ts || [] : data?.steps || [],
            y: data?.values || [],
            raw: data?.raw || [],
            xOrigin: xMode === "time" ? runOriginTs.get(rm.runId) : undefined,
          };
        })
      );
    }
    return map;
  }, [targetRunIds, runs, metricNamesToFetch, compareQuery.data, xMode]);

  const activeHighlight = hoveredRunId || focusedRunId;

  function exportCsv() {
    if (!compareQuery.data) return;
    const rows: string[] = ["run_id,metric,step,ts,value"];
    for (const [rid, smap] of Object.entries(compareQuery.data.runs)) {
      for (const [metric, s] of Object.entries(smap)) {
        for (let i = 0; i < s.steps.length; i++) {
          rows.push(`${rid},${metric},${s.steps[i]},${s.ts[i]},${s.values[i]}`);
        }
      }
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `venus-insight-metrics-${targetRunIds[0] || "compare"}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const gridClass =
    cols === 3
      ? "grid-cols-1 md:grid-cols-2 xl:grid-cols-3"
      : cols === 2
        ? "grid-cols-1 lg:grid-cols-2"
        : "grid-cols-1 @[640px]:grid-cols-2 @[920px]:grid-cols-3";

  return (
    <div className="flex h-full min-h-0">
      {/* Left Family & Compare Sidebar */}
      <aside className="hidden lg:flex w-[240px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 p-3.5 space-y-4 overflow-y-auto">
        <div>
          <div className="px-2 text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
            Metric Families
          </div>
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => setSelectedFamily("all")}
              className={`flex h-7 w-full items-center justify-between rounded-[4px] px-2.5 text-[12px] cursor-pointer ${
                selectedFamily === "all"
                  ? "bg-[var(--bg-active)] text-[var(--ink-primary)] font-medium"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <span>All Families</span>
              <span className="mono text-[11px] text-[var(--ink-muted)]">{catalogQuery.data?.metrics.length ?? 0}</span>
            </button>

            {(catalogQuery.data?.families || []).map((fam) => (
              <button
                key={fam.id}
                type="button"
                onClick={() => setSelectedFamily(fam.id)}
                className={`flex h-7 w-full items-center justify-between rounded-[4px] px-2.5 text-[12px] cursor-pointer ${
                  selectedFamily === fam.id
                    ? "bg-[var(--bg-active)] text-[var(--ink-primary)] font-medium"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                }`}
              >
                <span className="truncate">{fam.label}</span>
                <span className="mono text-[11px] text-[var(--ink-muted)]">{fam.count}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="border-t border-[var(--border-subtle)] pt-3.5">
          <div className="flex items-center justify-between px-2 mb-1.5">
            <span className="section-label">
              Overlay Runs ({targetRunIds.length})
            </span>
            <div className="flex items-center gap-2 text-[11px] font-medium">
              {liveRuns.length > 0 && (
                <button
                  type="button"
                  onClick={() => onSetCompareRuns(liveRuns.map((r) => r.run_id))}
                  className="text-[var(--accent-emerald)] hover:underline cursor-pointer"
                >
                  Live
                </button>
              )}
              <button
                type="button"
                onClick={() => onSetCompareRuns(runs.map((r) => r.run_id))}
                className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
              >
                All
              </button>
              {targetRunIds.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    onSetCompareRuns([]);
                    setFocusedRunId(null);
                  }}
                  className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="space-y-0.5">
            {runs.map((r, idx) => {
              const checked = targetRunIds.includes(r.run_id);
              const isFocused = focusedRunId === r.run_id;
              const color = colorForRun(r, idx);
              return (
                <div
                  key={r.run_id}
                  data-testid={`overlay-run-${r.run_id}`}
                  onMouseEnter={() => checked && setHoveredRunId(r.run_id)}
                  onMouseLeave={() => setHoveredRunId((cur) => (cur === r.run_id ? null : cur))}
                  className={`group flex h-7 items-center gap-2 rounded-[4px] px-2 text-[12px] select-none transition-colors ${
                    isFocused
                      ? "bg-[var(--bg-active)] ring-1 ring-[var(--border-strong)]"
                      : "hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <Checkbox
                    ariaLabel={`Toggle ${r.display_name}`}
                    checked={checked}
                    onChange={() => onToggleCompare(r.run_id)}
                  />
                  <button
                    type="button"
                    onClick={() => {
                      if (!checked) {
                        onToggleCompare(r.run_id);
                        setFocusedRunId(r.run_id);
                      } else {
                        setFocusedRunId((cur) => (cur === r.run_id ? null : r.run_id));
                      }
                    }}
                    title={isFocused ? "Click to clear focus" : "Click to focus this run's curve"}
                    className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
                  >
                    <span className="status-dot" style={{ background: color }} />
                    <span
                      className={`mono truncate flex-1 ${
                        isFocused
                          ? "font-semibold text-[var(--ink-primary)]"
                          : checked
                            ? "text-[var(--ink-primary)]"
                            : "text-[var(--ink-muted)]"
                      }`}
                    >
                      {r.display_name}
                    </span>
                    {r.is_live && (
                      <span
                        className="inline-block h-1.5 w-1.5 rounded-full bg-[var(--accent-emerald)] animate-pulse shrink-0"
                        title="Live running"
                      />
                    )}
                    {checked && (
                      <Eye
                        className={`h-3 w-3 shrink-0 transition-opacity ${
                          isFocused
                            ? "opacity-100 text-[var(--ink-primary)]"
                            : "opacity-0 group-hover:opacity-60 text-[var(--ink-muted)]"
                        }`}
                      />
                    )}
                  </button>
                </div>
              );
            })}
          </div>
          <div className="px-2 pt-2 text-[10px] text-[var(--ink-muted)] leading-snug">
            Hover a run to preview; click name or legend to focus curve.
          </div>
        </div>
      </aside>

      {/* Main Chart Studio */}
      <div className="@container flex-1 min-w-0 overflow-y-auto p-6 space-y-5">
        {/* Sticky Control Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {targetRunIds.map((rid) => {
              const idx = runs.findIndex((r) => r.run_id === rid);
              const r = runs[idx];
              if (!r) return null;
              const isFocused = focusedRunId === rid;
              const isDimmed = Boolean(activeHighlight && activeHighlight !== rid);
              return (
                <span
                  key={rid}
                  data-testid={`run-chip-${rid}`}
                  onMouseEnter={() => setHoveredRunId(rid)}
                  onMouseLeave={() => setHoveredRunId((cur) => (cur === rid ? null : cur))}
                  className={`run-chip ${
                    isFocused
                      ? "border-[var(--ink-primary)] bg-[var(--bg-active)]"
                      : "hover:bg-[var(--bg-hover)]"
                  }`}
                  style={{ opacity: isDimmed ? 0.45 : 1 }}
                >
                  <button
                    type="button"
                    onClick={() => setFocusedRunId((cur) => (cur === rid ? null : rid))}
                    className="inline-flex items-center gap-1.5 cursor-pointer"
                    title={isFocused ? "Click to unfocus curve" : "Click to focus curve"}
                  >
                    <span className="status-dot" style={{ background: colorForRun(r, idx) }} />
                    <span className="font-medium">{r.display_name}</span>
                    {r.is_live && (
                      <span className="rounded-[2px] bg-[var(--accent-emerald)]/15 px-1 py-0.5 text-[9px] font-semibold uppercase text-[var(--accent-emerald)]">
                        LIVE
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    aria-label={`Remove ${r.display_name}`}
                    onClick={() => onToggleCompare(rid)}
                    className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              );
            })}
            {focusedRunId && (
              <button
                type="button"
                onClick={() => setFocusedRunId(null)}
                className="btn-ghost text-[var(--ink-muted)]"
              >
                Clear focus
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SearchInput
              value={search}
              onChange={setSearch}
              placeholder="Filter metrics…"
              className="w-[196px]"
            />

            <div className="segmented">
              <button type="button" data-active={xMode === "step"} onClick={() => setXMode("step")} className="segmented-item">
                Step
              </button>
              <button type="button" data-active={xMode === "time"} onClick={() => setXMode("time")} className="segmented-item">
                Minutes
              </button>
            </div>

            <label className="flex items-center gap-2 border border-[var(--border-strong)] bg-[var(--bg-surface)] rounded-[4px] px-2.5 h-[28px] text-[12px] text-[var(--ink-secondary)]">
              <span>EMA</span>
              <input
                type="range"
                min={0}
                max={0.95}
                step={0.05}
                value={smooth}
                onChange={(e) => setSmooth(Number(e.target.value))}
                className="range-slider w-[68px]"
              />
              <span className="mono w-[28px] text-right">{smooth.toFixed(2)}</span>
            </label>

            <button
              type="button"
              onClick={() => setCols((c) => (c === "auto" ? 3 : c === 3 ? 2 : "auto"))}
              title="Grid columns: Auto (3 cols when wide) / 3 col / 2 col"
              className="btn-outline mono"
            >
              {cols === "auto" ? "Auto col" : `${cols} col`}
            </button>

            <button type="button" onClick={exportCsv} disabled={targetRunIds.length === 0} className="btn-outline">
              <Download className="h-3.5 w-3.5" /> CSV
            </button>
          </div>
        </div>

        {/* Empty State when 0 runs selected */}
        {targetRunIds.length === 0 ? (
          <div className="surface-panel p-10 text-center space-y-3">
            <div className="text-[14px] font-medium text-[var(--ink-primary)]">No runs selected</div>
            <p className="text-[12px] text-[var(--ink-muted)]">
              Check one or more runs in the Overlay Runs list to compare their training curves.
            </p>
            <div className="flex items-center justify-center gap-2 pt-1">
              {activeRunId && (
                <button type="button" onClick={() => onSetCompareRuns([activeRunId])} className="btn-primary">
                  Select active run
                </button>
              )}
              {runs.length > 0 && (
                <button type="button" onClick={() => onSetCompareRuns(runs.slice(0, 4).map((r) => r.run_id))} className="btn-outline">
                  Select recent runs
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            {/* Pinned Charts Section */}
            {pinnedMetrics.length > 0 && (
              <section className="space-y-3">
                <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1.5">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-amber)]">
                    <Pin className="h-3.5 w-3.5" /> Pinned ({pinnedMetrics.length})
                  </div>
                  <button type="button" onClick={() => setPinnedMetrics([])} className="btn-ghost btn-sm">
                    Clear pins
                  </button>
                </div>
                <div className={`grid gap-4 ${gridClass}`}>
                  {pinnedMetrics.map((name) => (
                    <UPlotChart
                      key={`pin-${name}`}
                      title={name}
                      series={seriesByMetric.get(name) || []}
                      xMode={xMode}
                      showRawGhost={smooth > 0}
                      dark={dark}
                      pinned
                      onTogglePin={() => togglePinMetric(name)}
                      highlightedRunId={hoveredRunId}
                      focusedRunId={focusedRunId}
                      onHoverRun={setHoveredRunId}
                      onFocusRun={setFocusedRunId}
                    />
                  ))}
                </div>
              </section>
            )}

            {/* Family Sections */}
            {catalogQuery.isLoading ? (
              <div className="surface-panel p-8 text-center text-[12px] text-[var(--ink-muted)]">Loading metric catalog…</div>
            ) : groupedByFamily.length === 0 ? (
              <div className="surface-panel p-8 text-center text-[12px] text-[var(--ink-muted)]">
                No metrics match the current filter.
              </div>
            ) : (
              groupedByFamily.map((group) => {
                const isCollapsed = Boolean(collapsedFamilies[group.id]);
                const items = group.items.filter((m) => metricNamesToFetch.includes(m.name));
                if (items.length === 0) return null;
                return (
                  <section key={group.id} className="space-y-3">
                    <button
                      type="button"
                      onClick={() => setCollapsedFamilies((prev) => ({ ...prev, [group.id]: !prev[group.id] }))}
                      className="flex w-full items-center justify-between border-b border-[var(--border-subtle)] pb-1.5 text-left cursor-pointer group"
                    >
                      <span className="section-label flex items-center gap-1.5 group-hover:text-[var(--ink-primary)]">
                        {isCollapsed ? <ChevronRight className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                        {group.label}
                        <span className="mono text-[11px] font-normal text-[var(--ink-muted)]">({items.length})</span>
                      </span>
                    </button>
                    {!isCollapsed && (
                      <div className={`grid gap-4 ${gridClass}`}>
                        {items.map((m) => (
                          <UPlotChart
                            key={m.name}
                            title={m.name}
                            subtitle={`${m.count} pts · step ${m.max_step}`}
                            series={seriesByMetric.get(m.name) || []}
                            xMode={xMode}
                            showRawGhost={smooth > 0}
                            dark={dark}
                            pinned={pinnedMetrics.includes(m.name)}
                            onTogglePin={() => togglePinMetric(m.name)}
                            highlightedRunId={hoveredRunId}
                            focusedRunId={focusedRunId}
                            onHoverRun={setHoveredRunId}
                            onFocusRun={setFocusedRunId}
                          />
                        ))}
                      </div>
                    )}
                  </section>
                );
              })
            )}
          </>
        )}
      </div>
    </div>
  );
}
