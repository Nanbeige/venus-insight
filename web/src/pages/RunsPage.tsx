import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  GanttChart,
  ListChecks,
  Pencil,
  Pin,
  X,
} from "lucide-react";
import { api, colorForRun, fmtDur, fmtNum, fmtPct, RUN_PALETTE, type RunSummary } from "@/lib/api";
import { Checkbox } from "@/components/Checkbox";
import { SearchInput } from "@/components/SearchInput";
import { Sparkline } from "@/components/Sparkline";
import { fmtInt, modelBasename } from "@/lib/format";

interface RunsPageProps {
  runs: RunSummary[];
  activeRunId: string;
  compareRunIds: string[];
  onSelectRun: (runId: string) => void;
  onToggleCompare: (runId: string) => void;
  onSetCompareRuns: (runIds: string[]) => void;
  onRefresh: () => void;
}

type SortKey = "reward" | "kl" | "truncation" | "max_step" | "sample_count" | "gpu_count" | "duration_s";

export function RunsPage({
  runs,
  activeRunId,
  compareRunIds,
  onSelectRun,
  onToggleCompare,
  onSetCompareRuns,
  onRefresh,
}: RunsPageProps) {
  const [search, setSearch] = useState("");
  const [fwFilter, setFwFilter] = useState<string>("all");
  const [sortKey, setSortKey] = useState<SortKey | null>(null);
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [editingRun, setEditingRun] = useState<RunSummary | null>(null);
  const [editName, setEditName] = useState("");
  const [editColor, setEditColor] = useState("");
  const [editNotes, setEditNotes] = useState("");
  const [editTags, setEditTags] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!editingRun) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setEditingRun(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [editingRun]);

  const navigate = useNavigate();

  const frameworks = useMemo(() => ["all", ...Array.from(new Set(runs.map((r) => r.framework))).sort()], [runs]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = runs.filter((r) => {
      if (fwFilter !== "all" && r.framework !== fwFilter) return false;
      if (!q) return true;
      return (
        r.run_id.toLowerCase().includes(q) ||
        r.display_name.toLowerCase().includes(q) ||
        r.model.toLowerCase().includes(q) ||
        r.notes.toLowerCase().includes(q) ||
        r.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
    if (!sortKey) return list;
    const valOf = (r: RunSummary): number => {
      if (sortKey === "reward") return r.kpis.reward ?? -Infinity;
      if (sortKey === "kl") return r.kpis.kl ?? -Infinity;
      if (sortKey === "truncation") return r.kpis.truncation ?? -Infinity;
      return r[sortKey] ?? 0;
    };
    return [...list].sort((a, b) => {
      const va = valOf(a);
      const vb = valOf(b);
      if (va === vb) return 0;
      const diff = va - vb;
      return sortDir === "desc" ? -diff : diff;
    });
  }, [runs, search, fwFilter, sortKey, sortDir]);

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      if (sortDir === "desc") setSortDir("asc");
      else setSortKey(null);
    } else {
      setSortKey(key);
      setSortDir("desc");
    }
  }

  function renderSortIcon(key: SortKey) {
    if (sortKey !== key) return <ArrowUpDown className="h-3 w-3 opacity-35" />;
    return sortDir === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />;
  }

  function openEditor(run: RunSummary) {
    setEditingRun(run);
    setEditName(run.display_name);
    setEditColor(run.color || RUN_PALETTE[0]);
    setEditNotes(run.notes || "");
    setEditTags((run.tags || []).join(", "));
  }

  async function saveEditor() {
    if (!editingRun) return;
    setSaving(true);
    try {
      await api.patchRunMeta(editingRun.run_id, {
        display_name: editName.trim() || editingRun.run_id,
        color: editColor,
        notes: editNotes,
        tags: editTags
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
      });
      setEditingRun(null);
      onRefresh();
    } finally {
      setSaving(false);
    }
  }

  async function togglePin(run: RunSummary) {
    await api.patchRunMeta(run.run_id, { pinned: !run.pinned });
    onRefresh();
  }

  const allFilteredSelected = filtered.length > 0 && filtered.every((r) => compareRunIds.includes(r.run_id));
  const someFilteredSelected = !allFilteredSelected && filtered.some((r) => compareRunIds.includes(r.run_id));
  const totalSamples = runs.reduce((a, r) => a + r.sample_count, 0);
  const maxGpus = runs.reduce((a, r) => Math.max(a, r.gpu_count), 0);
  const liveCount = runs.filter((r) => r.is_live).length;

  return (
    <div className="mx-auto max-w-[1440px] p-6 space-y-5">
      {/* Header & KPI Strip */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="page-title">Experiment Runs</h1>
          <p className="page-subtitle">
            Single-track Parquet + DuckDB runs across Slime, verl, vLLM, and Venus extensions · double-click a run to open
          </p>
        </div>

        <div className="flex items-center gap-6 surface-panel px-4 py-2">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Runs</div>
            <div className="mono text-[16px] font-semibold">{runs.length}</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Live</div>
            <div className="mono text-[16px] font-semibold text-[var(--accent-emerald)]">{liveCount}</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Samples</div>
            <div className="mono text-[16px] font-semibold">{fmtInt(totalSamples)}</div>
          </div>
          <div className="h-6 w-px bg-[var(--border-subtle)]" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Peak Fleet</div>
            <div className="mono text-[16px] font-semibold">{maxGpus} GPU</div>
          </div>
        </div>
      </div>

      {/* Filter & Multi-Select Compare Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <SearchInput
            value={search}
            onChange={setSearch}
            placeholder="Filter runs, models, tags, notes…"
            className="w-[260px]"
          />
          <div className="segmented">
            {frameworks.map((fw) => (
              <button
                key={fw}
                type="button"
                data-active={fwFilter === fw}
                onClick={() => setFwFilter(fw)}
                className="segmented-item uppercase tracking-wide"
              >
                {fw}
              </button>
            ))}
          </div>
        </div>

        {compareRunIds.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="hidden md:flex items-center gap-1.5">
              {compareRunIds.slice(0, 4).map((rid) => {
                const idx = runs.findIndex((r) => r.run_id === rid);
                const r = runs[idx];
                if (!r) return null;
                return (
                  <span
                    key={rid}
                    className="run-chip"
                  >
                    <span className="status-dot" style={{ background: colorForRun(r, idx) }} />
                    <span className="max-w-[110px] truncate">{r.display_name}</span>
                    <button type="button" aria-label={`Remove ${r.display_name}`} onClick={() => onToggleCompare(rid)} className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer">
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                );
              })}
            </div>
            <button type="button" onClick={() => navigate("/metrics")} className="btn-primary">
              <Activity className="h-3.5 w-3.5" />
              Compare {compareRunIds.length}
            </button>
            <button type="button" onClick={() => onSetCompareRuns([])} className="btn-ghost">
              Clear
            </button>
          </div>
        )}
      </div>

      {/* High-Density Sortable Runs Table */}
      <div className="surface-panel overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/70 text-[11px] font-medium uppercase tracking-wider text-[var(--ink-muted)] select-none">
              <th className="w-10 px-3 py-2.5 text-center">
                <Checkbox
                  ariaLabel="Select all runs"
                  checked={allFilteredSelected}
                  indeterminate={someFilteredSelected}
                  onChange={() =>
                    onSetCompareRuns(
                      allFilteredSelected
                        ? compareRunIds.filter((id) => !filtered.some((r) => r.run_id === id))
                        : Array.from(new Set([...compareRunIds, ...filtered.map((r) => r.run_id)]))
                    )
                  }
                />
              </th>
              <th className="px-3 py-2.5 whitespace-nowrap">Run</th>
              <th className="px-3 py-2.5 whitespace-nowrap">Stack</th>
              <th className="px-3 py-2.5">
                <button type="button" onClick={() => toggleSort("reward")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  Reward {renderSortIcon("reward")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("kl")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  KL {renderSortIcon("kl")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("truncation")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  Trunc % {renderSortIcon("truncation")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("max_step")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  Steps {renderSortIcon("max_step")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("sample_count")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  Samples {renderSortIcon("sample_count")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("gpu_count")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  GPUs {renderSortIcon("gpu_count")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right">
                <button type="button" onClick={() => toggleSort("duration_s")} className="inline-flex items-center gap-1 whitespace-nowrap cursor-pointer hover:text-[var(--ink-primary)]">
                  Duration {renderSortIcon("duration_s")}
                </button>
              </th>
              <th className="px-3 py-2.5 text-right whitespace-nowrap">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {filtered.map((run, idx) => {
              const color = colorForRun(run, idx);
              const isSelected = run.run_id === activeRunId;
              const isCompared = compareRunIds.includes(run.run_id);
              const truncHigh = (run.kpis.truncation ?? 0) > 0.5;
              return (
                <tr
                  key={run.run_id}
                  onClick={() => onSelectRun(run.run_id)}
                  onDoubleClick={() => {
                    onSelectRun(run.run_id);
                    navigate(run.metric_count > 0 ? "/metrics" : "/timeline");
                  }}
                  className={`group cursor-pointer transition-colors hover:bg-[var(--bg-hover)] ${
                    isSelected ? "bg-[var(--bg-hover)]/65" : ""
                  }`}
                >
                  <td className="px-3 py-3 text-center" onClick={(e) => e.stopPropagation()}>
                    <Checkbox
                      ariaLabel={`Compare ${run.display_name}`}
                      checked={isCompared}
                      onChange={() => onToggleCompare(run.run_id)}
                    />
                  </td>

                  <td className="px-3 py-3">
                    <div className="flex items-start gap-2.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          togglePin(run);
                        }}
                        title={run.pinned ? "Unpin run" : "Pin run to top"}
                        aria-label={run.pinned ? "Unpin run" : "Pin run to top"}
                        className={`mt-0.5 cursor-pointer ${run.pinned ? "text-[var(--accent-amber)]" : "text-[var(--ink-muted)]/35 hover:text-[var(--ink-muted)]"}`}
                      >
                        <Pin className="h-3.5 w-3.5" />
                      </button>
                      <span className="status-dot mt-1.5" style={{ background: run.is_live ? "var(--accent-emerald)" : color }} />
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="mono text-[13px] font-medium text-[var(--ink-primary)]">{run.display_name}</span>
                          {run.is_live && (
                            <span className="mono rounded-[2px] bg-[var(--accent-emerald)]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--accent-emerald)]">
                              LIVE
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
                          {run.model && <span title={run.model}>{modelBasename(run.model)}</span>}
                          {run.tags.slice(0, 3).map((t) => (
                            <span key={t} className="rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 px-1 text-[10px] mono">
                              {t}
                            </span>
                          ))}
                          {run.notes && <span className="italic truncate max-w-[200px]">“{run.notes}”</span>}
                        </div>
                      </div>
                    </div>
                  </td>

                  <td className="px-3 py-3">
                    <span className="mono rounded-[3px] border border-[var(--border-subtle)] bg-[var(--bg-rail)] px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-[var(--ink-secondary)]">
                      {run.framework}
                    </span>
                  </td>

                  <td className="px-3 py-3">
                    <div className="flex items-center gap-3">
                      <span className="mono text-[12px] font-medium w-[52px]">{fmtNum(run.kpis.reward, 3)}</span>
                      <Sparkline values={run.sparkline} color={color} />
                    </div>
                  </td>

                  <td className="mono px-3 py-3 text-right text-[12px] text-[var(--ink-secondary)]">
                    {fmtNum(run.kpis.kl, 3)}
                  </td>

                  <td className={`mono px-3 py-3 text-right text-[12px] font-medium ${truncHigh ? "text-[var(--accent-red)]" : "text-[var(--ink-secondary)]"}`}>
                    {fmtPct(run.kpis.truncation)}
                  </td>

                  <td className="mono px-3 py-3 text-right text-[12px]">{run.max_step}</td>
                  <td className="mono px-3 py-3 text-right text-[12px]">{fmtInt(run.sample_count)}</td>
                  <td className="mono px-3 py-3 text-right text-[12px]">{run.gpu_count || "—"}</td>
                  <td className="mono px-3 py-3 text-right text-[12px] text-[var(--ink-muted)]">{fmtDur(run.duration_s)}</td>

                  <td className="px-3 py-3 text-right" onClick={(e) => e.stopPropagation()}>
                    <div className="inline-flex items-center gap-1">
                      <button
                        type="button"
                        title="Open Metrics" aria-label="Open Metrics"
                        disabled={run.metric_count === 0}
                        onClick={() => {
                          onSelectRun(run.run_id);
                          navigate("/metrics");
                        }}
                        className="btn-outline h-[24px] px-1.5"
                      >
                        <Activity className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        title="Open Rollouts" aria-label="Open Rollouts"
                        disabled={run.sample_count === 0}
                        onClick={() => {
                          onSelectRun(run.run_id);
                          navigate("/rollouts");
                        }}
                        className="btn-outline h-[24px] px-1.5"
                      >
                        <ListChecks className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        title="Open Timeline" aria-label="Open Timeline"
                        disabled={!run.has_timeline}
                        onClick={() => {
                          onSelectRun(run.run_id);
                          navigate("/timeline");
                        }}
                        className="btn-outline h-[24px] px-1.5"
                      >
                        <GanttChart className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        title="Edit run metadata" aria-label="Edit run metadata"
                        onClick={() => openEditor(run)}
                        className="btn-ghost h-[24px] px-1.5"
                      >
                        <Pencil className="h-3 w-3" />
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Inline Run Metadata Modal */}
      {editingRun && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 backdrop-blur-[2px] p-4"
          onClick={() => setEditingRun(null)}
        >
          <div
            role="dialog" aria-modal="true" aria-label="Edit Run Metadata" className="w-full max-w-[440px] rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
              <div>
                <div className="text-[13px] font-semibold">Edit Run Metadata</div>
                <div className="mono text-[11px] text-[var(--ink-muted)]">{editingRun.run_id}</div>
              </div>
              <button type="button" onClick={() => setEditingRun(null)} aria-label="Close modal" className="btn-ghost btn-icon-sm">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="p-4 space-y-3.5">
              <div className="space-y-1">
                <label className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">Display Name</label>
                <input value={editName} onChange={(e) => setEditName(e.target.value)} className="input-field w-full mono" />
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">Series Color</label>
                <div className="flex items-center gap-2">
                  {RUN_PALETTE.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => setEditColor(c)}
                      className={`h-6 w-6 rounded-[3px] cursor-pointer transition-transform ${
                        editColor === c ? "ring-2 ring-[var(--ink-primary)] ring-offset-2 ring-offset-[var(--bg-elevated)] scale-105" : ""
                      }`}
                      style={{ background: c }}
                    />
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">Tags (comma-separated)</label>
                <input value={editTags} onChange={(e) => setEditTags(e.target.value)} className="input-field w-full mono" placeholder="grpo, fp8, baseline" />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">Notes</label>
                <textarea
                  rows={3}
                  value={editNotes}
                  onChange={(e) => setEditNotes(e.target.value)}
                  className="w-full rounded-[4px] border border-[var(--border-strong)] bg-[var(--bg-surface)] p-2.5 text-[12px] text-[var(--ink-primary)] outline-none focus:border-[var(--ink-secondary)]"
                  placeholder="Experiment observations, hyperparameters, or failure notes…"
                />
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 border-t border-[var(--border-subtle)] px-4 py-3">
              <button type="button" onClick={() => setEditingRun(null)} className="btn-outline">
                Cancel
              </button>
              <button type="button" disabled={saving} onClick={saveEditor} className="btn-primary">
                {saving ? "Saving…" : "Save Changes"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
