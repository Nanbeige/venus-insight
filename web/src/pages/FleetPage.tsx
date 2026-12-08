import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Activity, AlertOctagon, ChevronDown, Cpu, Filter, GanttChart, Server, Wrench } from "lucide-react";
import { ComputeAnalyticsPanel } from "@/components/ComputeAnalyticsPanel";
import { SearchInput } from "@/components/SearchInput";
import { api, fmtNum } from "@/lib/api";
import { fmtInt } from "@/lib/format";

const ENGINE_PAGE_STEP = 12;
const GPU_PAGE_STEP = 24;

export function FleetPage({ activeRunId }: { activeRunId: string }) {
  const [eventFilter, setEventFilter] = useState<"all" | "faults" | "engine" | "infra">("all");
  const [expandedEngines, setExpandedEngines] = useState<Record<string, boolean>>({});
  const [engineSearch, setEngineSearch] = useState("");
  const [engineLimit, setEngineLimit] = useState(ENGINE_PAGE_STEP);
  const [gpuSearch, setGpuSearch] = useState("");
  const [gpuSort, setGpuSort] = useState<"node" | "low_util" | "high_vram">("node");
  const [gpuLimit, setGpuLimit] = useState(GPU_PAGE_STEP);
  const navigate = useNavigate();

  useEffect(() => {
    setEngineLimit(ENGINE_PAGE_STEP);
    setGpuLimit(GPU_PAGE_STEP);
    setEngineSearch("");
    setGpuSearch("");
  }, [activeRunId]);

  const fleetQuery = useQuery({
    queryKey: ["fleet", activeRunId],
    queryFn: () => api.fleet(activeRunId),
    enabled: Boolean(activeRunId),
    placeholderData: keepPreviousData,
  });

  const diagQuery = useQuery({
    queryKey: ["diagnostics", activeRunId],
    queryFn: () => api.diagnostics(activeRunId),
    enabled: Boolean(activeRunId),
    placeholderData: keepPreviousData,
  });

  const data = fleetQuery.data;
  const computeQuery = useQuery({
    queryKey: ["compute", activeRunId],
    queryFn: () => api.compute(activeRunId),
    enabled: Boolean(activeRunId),
    placeholderData: keepPreviousData,
  });

  const diag = diagQuery.data;
  const compute = computeQuery.data;

  const stats = useMemo(() => {
    const gpus = data?.gpus || [];
    const engines = data?.engines || [];
    const events = data?.events || [];
    const meanUtil = gpus.length ? gpus.reduce((a, g) => a + g.avg_util, 0) / gpus.length : 0;
    const peakVramGb = gpus.length ? Math.max(...gpus.map((g) => g.max_mem_mb)) / 1024 : 0;
    const totalPower = gpus.reduce((a, g) => a + g.avg_power_w, 0);
    const faults = events.filter((e) => {
      const et = String(e.event_type || "").toLowerCase();
      return et.includes("fault") || et.includes("error");
    }).length;
    return { gpuCount: gpus.length, engineCount: engines.length, meanUtil, peakVramGb, totalPower, faults };
  }, [data]);

  const filteredEngines = useMemo(() => {
    const list = data?.engines || [];
    const q = engineSearch.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (e) =>
        e.addr.toLowerCase().includes(q) ||
        e.backend.toLowerCase().includes(q) ||
        e.worker_type.toLowerCase().includes(q)
    );
  }, [data, engineSearch]);

  const filteredGpus = useMemo(() => {
    const list = [...(data?.gpus || [])];
    const q = gpuSearch.trim().toLowerCase();
    const matched = q
      ? list.filter((g) => `${g.node} gpu ${g.gpu}`.toLowerCase().includes(q))
      : list;
    if (gpuSort === "low_util") {
      matched.sort((a, b) => a.avg_util - b.avg_util || a.node.localeCompare(b.node));
    } else if (gpuSort === "high_vram") {
      matched.sort((a, b) => b.max_mem_mb - a.max_mem_mb || a.node.localeCompare(b.node));
    }
    return matched;
  }, [data, gpuSearch, gpuSort]);

  const filteredEvents = useMemo(() => {
    const evs = data?.events || [];
    return evs.filter((ev) => {
      const et = String(ev.event_type || "").toLowerCase();
      const cat = String(ev.category || "").toLowerCase();
      if (eventFilter === "faults") return et.includes("fault") || et.includes("error");
      if (eventFilter === "engine") return cat === "engine" || et.includes("engine");
      if (eventFilter === "infra") return cat === "infra";
      return true;
    });
  }, [data, eventFilter]);

  return (
    <div className="mx-auto max-w-[1440px] p-6 space-y-6">
      {/* Header + Fleet KPI Summary Strip */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="page-title">Fleet &amp; Serving Health</h1>
          <p className="page-subtitle">
            Log-prob parity &amp; MoE R3, data buffer funnel, serving engines, GPU hardware matrix, and lifecycle faults
          </p>
        </div>

        <div className="flex items-center gap-6 surface-panel px-4 py-2">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Engines</div>
            <div className="mono text-[16px] font-semibold">{fmtInt(stats.engineCount)}</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">GPUs</div>
            <div className="mono text-[16px] font-semibold">{fmtInt(stats.gpuCount)}</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Avg Util</div>
            <div className="mono text-[16px] font-semibold">{stats.meanUtil.toFixed(1)}%</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Peak VRAM</div>
            <div className="mono text-[16px] font-semibold">{stats.peakVramGb.toFixed(1)} GiB</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Faults</div>
            <div className={`mono text-[16px] font-semibold ${stats.faults > 0 ? "text-[var(--accent-red)]" : "text-[var(--accent-emerald)]"}`}>
              {stats.faults}
            </div>
          </div>
        </div>
      </div>

      {/* Algorithmic Compute Analytics: MFU, Sweep-Line Bubble, MAD Outliers */}
      {compute && <ComputeAnalyticsPanel data={compute} />}

      {/* 1. Log-Prob Parity & MoE R3 Routing Replay (Diagnostic-First) */}
      {diag && diag.parity.count > 0 && diag.parity.latest && (
        <section className="space-y-3" data-testid="fleet-parity-section">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 section-label">
              <Activity className="h-3.5 w-3.5" />
              <span>Log-Prob Parity &amp; MoE R3 Routing Replay ({fmtInt(diag.parity.count)} steps)</span>
            </div>
            <span
              className={`mono rounded px-2 py-0.5 text-[11px] font-medium uppercase ${
                diag.parity.latest.status === "critical"
                  ? "bg-[var(--accent-red)]/15 text-[var(--accent-red)]"
                  : diag.parity.latest.status === "warn"
                    ? "bg-[var(--accent-amber)]/15 text-[var(--accent-amber)]"
                    : "bg-[var(--accent-emerald)]/15 text-[var(--accent-emerald)]"
              }`}
            >
              {diag.parity.latest.status}
              {diag.parity.latest.r3_enabled ? ` · ${diag.parity.latest.r3_mode || "R3"} ACTIVE` : ""}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">LP MAE</div>
              <div className="mono text-[15px] font-semibold mt-0.5">{fmtNum(diag.parity.latest.lp_mae, 4)}</div>
            </div>
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Max |ΔLP|</div>
              <div className="mono text-[15px] font-semibold mt-0.5">{fmtNum(diag.parity.latest.lp_max_abs_diff, 4)}</div>
            </div>
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">KL Approx</div>
              <div className="mono text-[15px] font-semibold mt-0.5">{fmtNum(diag.parity.latest.lp_kl_approx, 4)}</div>
            </div>
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">IS Ratio P95</div>
              <div className="mono text-[15px] font-semibold mt-0.5">{fmtNum(diag.parity.latest.is_ratio_p95, 3)}</div>
            </div>
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">TIS Clip %</div>
              <div className="mono text-[15px] font-semibold mt-0.5">
                {diag.parity.latest.tis_clip_frac !== null ? `${(diag.parity.latest.tis_clip_frac * 100).toFixed(2)}%` : "—"}
              </div>
            </div>
            <div className="surface-panel px-3 py-2.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">R3 Coverage / H</div>
              <div className="mono text-[15px] font-semibold mt-0.5">
                {diag.parity.latest.r3_token_coverage !== null
                  ? `${(diag.parity.latest.r3_token_coverage * 100).toFixed(1)}%`
                  : diag.parity.latest.r3_enabled
                    ? "ON"
                    : "OFF"}
                {diag.parity.latest.r3_expert_entropy !== null ? ` · ${diag.parity.latest.r3_expert_entropy.toFixed(2)}` : ""}
              </div>
            </div>
          </div>

          {diag.parity.worst_samples.length > 0 && (
            <div className="surface-panel overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/70 text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <th className="px-3 py-2">Step / Sample</th>
                    <th className="px-3 py-2 text-right">Tokens</th>
                    <th className="px-3 py-2 text-right">LP MAE</th>
                    <th className="px-3 py-2 text-right">Max |ΔLP|</th>
                    <th className="px-3 py-2 text-right">KL Approx</th>
                    <th className="px-3 py-2">Token ΔLP Heatbar</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] text-[12px]">
                  {diag.parity.worst_samples.slice(0, 8).map((s, idx) => {
                    const diffs: number[] =
                      s.token_diffs || ((s as unknown as { token_deltas?: number[] }).token_deltas ?? []);
                    return (
                      <tr key={`${s.trainer_step}-${s.sample_id}-${idx}`} className="hover:bg-[var(--bg-hover)]/40">
                        <td className="mono px-3 py-2">
                          step {s.trainer_step ?? "—"} · #{s.sample_id}
                          {s.group_id !== null && <span className="text-[var(--ink-muted)]"> (g{s.group_id})</span>}
                        </td>
                        <td className="mono px-3 py-2 text-right text-[var(--ink-muted)]">{s.n_tokens ?? diffs.length}</td>
                        <td className="mono px-3 py-2 text-right">{fmtNum(s.lp_mae, 4)}</td>
                        <td className={`mono px-3 py-2 text-right ${s.lp_max_diff >= 0.5 ? "text-[var(--accent-red)]" : "text-[var(--ink-primary)]"}`}>
                          {fmtNum(s.lp_max_diff, 4)}
                        </td>
                        <td className="mono px-3 py-2 text-right">{fmtNum(s.kl_approx, 4)}</td>
                        <td className="px-3 py-2">
                          <div className="flex h-3 w-[180px] items-stretch overflow-hidden rounded-[2px] bg-[var(--bg-rail)]">
                            {diffs.slice(0, 48).map((d, ti) => {
                              const mag = Math.min(1, Math.abs(d) / 0.5);
                              const color =
                                Math.abs(d) >= 0.3
                                  ? "var(--accent-red)"
                                  : Math.abs(d) >= 0.1
                                    ? "var(--accent-amber)"
                                    : "var(--accent-emerald)";
                              return (
                                <div
                                  key={ti}
                                  title={`tok ${ti}: ΔLP=${d.toFixed(4)}`}
                                  style={{ flex: 1, background: color, opacity: 0.25 + 0.75 * mag }}
                                />
                              );
                            })}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* 2. Data Buffer & Filter Funnel */}
      {diag && diag.buffer.count > 0 && (
        <section className="space-y-3" data-testid="fleet-buffer-section">
          <div className="flex items-center gap-2 section-label">
            <Filter className="h-3.5 w-3.5" />
            <span>Data Buffer &amp; Filter Funnel ({fmtInt(diag.buffer.count)} steps)</span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div className="surface-panel p-4 space-y-3">
              <div className="grid grid-cols-4 gap-2 text-center">
                <div>
                  <div className="text-[10px] uppercase text-[var(--ink-muted)]">Generated</div>
                  <div className="mono text-[15px] font-semibold">{fmtInt(diag.buffer.summary.total_generated)}</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-[var(--ink-muted)]">Kept</div>
                  <div className="mono text-[15px] font-semibold text-[var(--accent-emerald)]">
                    {fmtInt(diag.buffer.summary.total_kept)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-[var(--ink-muted)]">Dropped</div>
                  <div className="mono text-[15px] font-semibold text-[var(--accent-amber)]">
                    {fmtInt(diag.buffer.summary.total_dropped)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-[var(--ink-muted)]">Keep Rate</div>
                  <div className="mono text-[15px] font-semibold">
                    {diag.buffer.summary.overall_keep_rate !== null
                      ? `${(diag.buffer.summary.overall_keep_rate * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>

              {diag.buffer.drop_reasons.length > 0 && (
                <div className="space-y-1.5 pt-2 border-t border-[var(--border-subtle)]">
                  <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Drop / Filter Reasons</div>
                  {diag.buffer.drop_reasons.map((dr) => (
                    <div key={dr.reason} className="space-y-0.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="mono text-[var(--ink-primary)]">{dr.reason}</span>
                        <span className="mono text-[var(--ink-muted)]">
                          {fmtInt(dr.count)} ({(dr.share * 100).toFixed(1)}%)
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded bg-[var(--bg-rail)] overflow-hidden">
                        <div
                          className="h-full bg-[var(--accent-amber)]"
                          style={{ width: `${Math.max(4, dr.share * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="surface-panel overflow-x-auto max-h-[260px] overflow-y-auto">
              <table className="w-full border-collapse text-left">
                <thead className="sticky top-0 bg-[var(--bg-rail)]">
                  <tr className="border-b border-[var(--border-subtle)] text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <th className="px-3 py-2">Step</th>
                    <th className="px-3 py-2">Stage</th>
                    <th className="px-3 py-2 text-right">Kept / Gen</th>
                    <th className="px-3 py-2 text-right">Keep %</th>
                    <th className="px-3 py-2 text-right">Staleness</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] text-[12px]">
                  {diag.buffer.series.slice(-20).reverse().map((b, i) => (
                    <tr key={`${b.step}-${i}`} className="hover:bg-[var(--bg-hover)]/40">
                      <td className="mono px-3 py-1.5">step {b.step}</td>
                      <td className="mono px-3 py-1.5 text-[11px] text-[var(--ink-muted)]">{b.stage}</td>
                      <td className="mono px-3 py-1.5 text-right">
                        {fmtInt(b.kept)} / {fmtInt(b.total_generated)}
                      </td>
                      <td className="mono px-3 py-1.5 text-right">{(b.keep_rate * 100).toFixed(1)}%</td>
                      <td className="mono px-3 py-1.5 text-right text-[var(--ink-muted)]">
                        {b.staleness_mean !== null ? `${b.staleness_mean.toFixed(2)} (max ${b.staleness_max ?? 0})` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* 3. Tool & Sandbox Execution Health */}
      {(data?.tools?.length ?? 0) > 0 && (
        <section className="space-y-3">
          <div className="flex items-center gap-2 section-label">
            <Wrench className="h-3.5 w-3.5" />
            <span>Tool &amp; Sandbox Execution ({data!.tools!.length})</span>
          </div>
          <div className="surface-panel overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/70 text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                  <th className="px-3 py-2.5">Tool</th>
                  <th className="px-3 py-2.5">Kind</th>
                  <th className="px-3 py-2.5 text-right">Calls</th>
                  <th className="px-3 py-2.5 text-right">Errors / Timeouts</th>
                  <th className="px-3 py-2.5 text-right">Avg / P95</th>
                  <th className="px-3 py-2.5 text-right">Avg Queue</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] text-[12px]">
                {data!.tools!.map((t) => (
                  <tr key={t.tool_name} className="hover:bg-[var(--bg-hover)]/40">
                    <td className="mono px-3 py-2.5 font-medium text-[var(--ink-primary)]">{t.tool_name}</td>
                    <td className="mono px-3 py-2.5 text-[11px] uppercase text-[var(--ink-muted)]">{t.step_kind}</td>
                    <td className="mono px-3 py-2.5 text-right">{fmtInt(t.calls)}</td>
                    <td className={`mono px-3 py-2.5 text-right ${t.errors + t.timeouts > 0 ? "text-[var(--accent-red-ink)]" : "text-[var(--accent-emerald-ink)]"}`}>
                      {t.errors} / {t.timeouts} ({(t.error_rate * 100).toFixed(1)}%)
                    </td>
                    <td className="mono px-3 py-2.5 text-right">
                      {t.avg_ms.toFixed(0)} / {t.p95_ms.toFixed(0)} ms
                    </td>
                    <td className="mono px-3 py-2.5 text-right text-[var(--ink-muted)]">
                      {t.avg_queue_ms > 0 ? `${t.avg_queue_ms.toFixed(0)} ms` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* 4. Serving Engines (Searchable + Bounded Pagination for 125+ Engines) */}
      <section className="space-y-3" data-testid="fleet-engines-section">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 section-label">
            <Server className="h-3.5 w-3.5" />
            <span>
              Serving Engines ({fmtInt(filteredEngines.length)}
              {engineSearch ? ` / ${fmtInt(data?.engines.length ?? 0)}` : ""})
            </span>
          </div>
          {(data?.engines.length ?? 0) > 6 && (
            <SearchInput
              value={engineSearch}
              onChange={(v) => {
                setEngineSearch(v);
                setEngineLimit(ENGINE_PAGE_STEP);
              }}
              placeholder="Filter engine addr / backend…"
              className="w-[230px]"
            />
          )}
        </div>

        {filteredEngines.length === 0 ? (
          <div className="surface-panel p-6 text-[12px] text-[var(--ink-muted)]">
            {(data?.engines.length ?? 0) === 0
              ? "No serving engines recorded for this run."
              : "No engines match the current filter."}
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-3.5">
              {filteredEngines.slice(0, engineLimit).map((eng) => {
                const isVllm = eng.backend === "vllm";
                const allMetrics = Object.entries(eng.metrics);
                const expanded = Boolean(expandedEngines[eng.addr]);
                const shownMetrics = expanded ? allMetrics : allMetrics.slice(0, 4);
                const kvMetric =
                  eng.metrics["vllm:gpu_cache_usage_perc"]?.latest ??
                  eng.metrics["vllm:kv_cache_usage_perc"]?.latest ??
                  eng.metrics["sglang:token_usage"]?.latest ??
                  eng.metrics["sglang_token_usage"]?.latest;
                const kvPct = kvMetric !== undefined && kvMetric !== null ? (kvMetric <= 1 ? kvMetric * 100 : kvMetric) : null;

                return (
                  <div key={eng.addr} data-testid="fleet-engine-card" className="surface-panel flex flex-col overflow-hidden">
                    <div className="p-3.5 space-y-2.5 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="mono rounded-[2px] px-1.5 py-0.5 text-[10px] font-semibold uppercase"
                            style={{
                              background: isVllm ? "rgba(139, 92, 246, 0.14)" : "rgba(14, 165, 233, 0.14)",
                              color: isVllm ? "var(--accent-violet)" : "var(--accent-sky)",
                            }}
                          >
                            {eng.backend}
                          </span>
                          <span className="mono text-[12px] font-medium truncate" title={eng.addr}>
                            {eng.addr}
                          </span>
                        </div>
                        <span className="mono text-[10px] text-[var(--ink-muted)] shrink-0">
                          {eng.worker_type} · {eng.gpus.length} GPU
                        </span>
                      </div>

                      {kvPct !== null && (
                        <div>
                          <div className="flex items-center justify-between text-[10px] mono text-[var(--ink-muted)] mb-1">
                            <span>KV Cache Usage</span>
                            <span className={kvPct > 85 ? "text-[var(--accent-red)] font-semibold" : "text-[var(--ink-primary)]"}>
                              {kvPct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-1.5 w-full rounded-[1px] bg-[var(--bg-active)] overflow-hidden">
                            <div
                              className="h-full"
                              style={{
                                width: `${Math.min(100, kvPct)}%`,
                                background: kvPct > 85 ? "var(--accent-red)" : kvPct > 65 ? "var(--accent-amber)" : "var(--accent-sky)",
                              }}
                            />
                          </div>
                        </div>
                      )}

                      {allMetrics.length > 0 ? (
                        <div className="grid grid-cols-2 gap-1.5">
                          {shownMetrics.map(([mname, mval]) => (
                            <div key={mname} className="rounded-[3px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/45 px-2 py-1.5 min-w-0">
                              <div className="mono truncate text-[10px] text-[var(--ink-muted)]" title={mname}>
                                {mname.replace(/^(vllm:|sglang:|sglang_)/, "")}
                              </div>
                              <div className="mono text-[12px] font-medium text-[var(--ink-primary)]">
                                {fmtNum(mval.latest, 3)}
                                <span className="ml-1 text-[10px] font-normal text-[var(--ink-muted)]">
                                  (max {fmtNum(mval.max, 2)})
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-[var(--ink-muted)]">Topology registered (no Prometheus scrape samples).</div>
                      )}
                    </div>

                    {allMetrics.length > 4 && (
                      <button
                        type="button"
                        onClick={() => setExpandedEngines((prev) => ({ ...prev, [eng.addr]: !prev[eng.addr] }))}
                        className="flex h-7 w-full items-center justify-center gap-1 border-t border-[var(--border-subtle)] bg-[var(--bg-rail)]/40 text-[11px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] cursor-pointer transition-colors"
                      >
                        <ChevronDown className={`h-3 w-3 transition-transform ${expanded ? "rotate-180" : ""}`} />
                        <span>{expanded ? "Show fewer metrics" : `Show all ${allMetrics.length} metrics`}</span>
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            {filteredEngines.length > engineLimit && (
              <div className="flex items-center justify-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setEngineLimit((n) => n + ENGINE_PAGE_STEP * 2)}
                  className="btn-outline mono text-[11px]"
                >
                  Show more engines ({engineLimit} / {fmtInt(filteredEngines.length)})
                </button>
                <button
                  type="button"
                  onClick={() => setEngineLimit(filteredEngines.length)}
                  className="btn-ghost mono text-[11px]"
                >
                  Show all
                </button>
              </div>
            )}
          </>
        )}
      </section>

      {/* 5. GPU Hardware Matrix (Searchable, Sortable for Straggler Discovery, Bounded for 1,000+ GPUs) */}
      <section className="space-y-3" data-testid="fleet-gpus-section">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 section-label">
            <Cpu className="h-3.5 w-3.5" />
            <span>
              GPU Hardware Matrix ({fmtInt(filteredGpus.length)}
              {gpuSearch ? ` / ${fmtInt(data?.gpus.length ?? 0)}` : ""})
            </span>
          </div>

          {(data?.gpus.length ?? 0) > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <div className="segmented">
                {(
                  [
                    ["node", "Node"],
                    ["low_util", "Low Util"],
                    ["high_vram", "High VRAM"],
                  ] as const
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    type="button"
                    data-active={gpuSort === id}
                    onClick={() => setGpuSort(id)}
                    className="segmented-item"
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <SearchInput
                value={gpuSearch}
                onChange={(v) => {
                  setGpuSearch(v);
                  setGpuLimit(GPU_PAGE_STEP);
                }}
                placeholder="Filter node / GPU…"
                className="w-[190px]"
              />
            </div>
          )}
        </div>

        {filteredGpus.length === 0 ? (
          <div className="surface-panel p-6 text-[12px] text-[var(--ink-muted)]">
            {(data?.gpus.length ?? 0) === 0
              ? "No GPU telemetry samples recorded for this run."
              : "No GPUs match the current filter."}
          </div>
        ) : (
          <div className="surface-panel overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/70 text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                  <th className="px-3 py-2.5">Node</th>
                  <th className="px-3 py-2.5">GPU</th>
                  <th className="px-3 py-2.5">Avg / Max Util</th>
                  <th className="px-3 py-2.5">Avg / Peak VRAM</th>
                  <th className="px-3 py-2.5 text-right">Avg Power</th>
                  <th className="px-3 py-2.5 text-right">Samples</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {filteredGpus.slice(0, gpuLimit).map((g) => {
                  const vramCap = Math.max(g.max_mem_mb, 48 * 1024);
                  const vramPct = Math.min(100, (g.avg_mem_mb / vramCap) * 100);
                  return (
                    <tr key={`${g.node}-${g.gpu}`} data-testid="fleet-gpu-row" className="hover:bg-[var(--bg-hover)]/40">
                      <td className="mono px-3 py-2 text-[12px]">{g.node}</td>
                      <td className="mono px-3 py-2 text-[12px] font-medium">GPU {g.gpu}</td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2.5">
                          <div className="h-1.5 w-24 rounded-[1px] bg-[var(--bg-active)] overflow-hidden">
                            <div
                              className="h-full"
                              style={{
                                width: `${Math.min(100, g.avg_util)}%`,
                                background: g.avg_util < 60 ? "var(--accent-amber)" : "var(--accent-blue)",
                              }}
                            />
                          </div>
                          <span className="mono text-[12px]">
                            {Number(g.avg_util).toFixed(1)}% / {Number(g.max_util).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2.5">
                          <div className="h-1.5 w-24 rounded-[1px] bg-[var(--bg-active)] overflow-hidden">
                            <div className="h-full bg-[var(--accent-violet)]" style={{ width: `${vramPct}%` }} />
                          </div>
                          <span className="mono text-[12px]">
                            {(g.avg_mem_mb / 1024).toFixed(1)} / {(g.max_mem_mb / 1024).toFixed(1)} GiB
                          </span>
                        </div>
                      </td>
                      <td className="mono px-3 py-2 text-right text-[12px]">{Number(g.avg_power_w).toFixed(0)} W</td>
                      <td className="mono px-3 py-2 text-right text-[12px] text-[var(--ink-muted)]">{g.samples}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {filteredGpus.length > gpuLimit && (
              <div className="flex items-center justify-center gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-rail)]/35 py-2">
                <button
                  type="button"
                  onClick={() => setGpuLimit((n) => n + GPU_PAGE_STEP * 2)}
                  className="btn-outline mono text-[11px]"
                >
                  Show more GPUs ({gpuLimit} / {fmtInt(filteredGpus.length)})
                </button>
                <button
                  type="button"
                  onClick={() => setGpuLimit(filteredGpus.length)}
                  className="btn-ghost mono text-[11px]"
                >
                  Show all
                </button>
              </div>
            )}
          </div>
        )}
      </section>

      {/* 6. Runtime & Fault Events */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 section-label">
            <AlertOctagon className="h-3.5 w-3.5" />
            <span>Lifecycle &amp; Fault Events ({fmtInt(filteredEvents.length)})</span>
          </div>

          <div className="segmented">
            {(["all", "faults", "engine", "infra"] as const).map((f) => (
              <button
                key={f}
                type="button"
                data-active={eventFilter === f}
                onClick={() => setEventFilter(f)}
                className="segmented-item uppercase tracking-wide"
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        {filteredEvents.length === 0 ? (
          <div className="surface-panel p-6 text-[12px] text-[var(--ink-muted)]">No events match this filter.</div>
        ) : (
          <div className="surface-panel divide-y divide-[var(--border-subtle)] max-h-[380px] overflow-y-auto">
            {filteredEvents.slice(0, 80).map((ev, i) => {
              const et = String(ev.event_type || "event");
              const isFault = et.includes("fault") || et.includes("error");
              return (
                <div key={i} className="flex items-center justify-between gap-4 px-3.5 py-2.5 text-[12px] hover:bg-[var(--bg-hover)]/40">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span
                      className="status-dot"
                      style={{ background: isFault ? "var(--accent-red)" : "var(--accent-sky)" }}
                    />
                    <span className={`mono font-medium ${isFault ? "text-[var(--accent-red)]" : "text-[var(--ink-primary)]"}`}>
                      {et}
                    </span>
                    {Boolean(ev.phase) && <span className="mono text-[11px] text-[var(--ink-muted)]">{String(ev.phase)}</span>}
                    {Boolean(ev.resource_id) && (
                      <span className="mono text-[11px] text-[var(--ink-secondary)] truncate">{String(ev.resource_id)}</span>
                    )}
                    {Boolean(ev.detail) && (
                      <span className="text-[12px] text-[var(--ink-secondary)] truncate">{String(ev.detail)}</span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {isFault && (
                      <button
                        type="button"
                        onClick={() => navigate("/timeline")}
                        className="btn-ghost btn-sm"
                      >
                        <GanttChart className="h-3 w-3" /> Timeline
                      </button>
                    )}
                    <span className="mono text-[11px] text-[var(--ink-muted)]">
                      {typeof ev.ts === "number" ? `${new Date(ev.ts * 1000).toISOString().slice(5, 19).replace("T", " ")} UTC` : "—"}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
