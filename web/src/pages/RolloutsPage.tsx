import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Code2,
  Columns2,
  Copy,
  Download,
  Layers,
  Wrench,
  X,
} from "lucide-react";
import { Checkbox } from "@/components/Checkbox";
import { SearchInput } from "@/components/SearchInput";
import { ConversationBlocksView } from "@/components/ConversationView";
import { cleanPreviewText } from "@/lib/parseConversation";
import { fmtInt } from "@/lib/format";
import { api, fmtNum, type RolloutGroupItem } from "@/lib/api";

interface RolloutsPageProps {
  activeRunId: string;
  onSelectRun: (runId: string) => void;
}

interface SelectedGroupKey {
  step: number | null;
  groupId: number;
}

function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={() => {
        navigator.clipboard?.writeText(text).catch(() => {});
        setCopied(true);
        setTimeout(() => setCopied(false), 1400);
      }}
      className="btn-ghost btn-sm"
    >
      {copied ? <Check className="h-3 w-3 text-[var(--accent-emerald)]" /> : <Copy className="h-3 w-3" />}
      <span>{copied ? "Copied" : label}</span>
    </button>
  );
}

const PAGE_SIZE = 50;

export function RolloutsPage({ activeRunId, onSelectRun }: RolloutsPageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const [mode, setMode] = useState<"split" | "samples" | "groups">("split");
  const [step, setStep] = useState<string>("");
  const [outcome, setOutcome] = useState<string>("");
  const [groupId, setGroupId] = useState<string>("");
  const [selectedGroup, setSelectedGroup] = useState<SelectedGroupKey | null>(null);
  const [groupSearch, setGroupSearch] = useState<string>("");
  const [quickFilter, setQuickFilter] = useState<"all" | "truncated" | "pos" | "neg">("all");
  const [onlyZeroStd, setOnlyZeroStd] = useState<boolean>(false);
  const [search, setSearch] = useState<string>("");
  const [page, setPage] = useState<number>(0);
  const [selectedSample, setSelectedSample] = useState<number | null>(null);
  const [showRawJson, setShowRawJson] = useState<boolean>(false);

  useEffect(() => {
    setPage(0);
  }, [activeRunId, step, outcome, groupId, selectedGroup?.step, selectedGroup?.groupId, quickFilter, search]);

  const urlRun = searchParams.get("run") || searchParams.get("run_id");
  const urlSample = searchParams.get("sample");
  const urlStep = searchParams.get("step");
  const urlGroup = searchParams.get("group");

  useEffect(() => {
    if (urlRun) onSelectRun(urlRun);
  }, [urlRun]);

  useEffect(() => {
    if (urlStep !== null) setStep(urlStep);
    if (urlGroup !== null) {
      setGroupId(urlGroup);
      const gn = Number(urlGroup);
      if (urlGroup !== "" && Number.isFinite(gn)) {
        const sn = urlStep !== null && urlStep !== "" && Number.isFinite(Number(urlStep)) ? Number(urlStep) : null;
        setSelectedGroup({ step: sn, groupId: gn });
      }
    }
    if (urlSample !== null && urlSample !== "") {
      const n = Number(urlSample);
      if (Number.isFinite(n)) setSelectedSample(n);
    }
  }, [urlStep, urlGroup, urlSample]);

  useEffect(() => {
    setSelectedSample(null);
    setSelectedGroup(null);
    setGroupId("");
    if (urlRun && urlRun !== activeRunId) {
      setSearchParams({}, { replace: true });
    }
  }, [activeRunId]);

  const effectiveSampleStep =
    selectedGroup !== null && selectedGroup.step !== null
      ? selectedGroup.step
      : step
        ? Number(step)
        : undefined;

  const effectiveSampleGroupId =
    selectedGroup !== null
      ? selectedGroup.groupId
      : groupId !== "" && Number.isFinite(Number(groupId))
        ? Number(groupId)
        : undefined;

  const rolloutsQuery = useQuery({
    queryKey: [
      "rollouts",
      activeRunId,
      effectiveSampleStep ?? "",
      outcome,
      effectiveSampleGroupId ?? "",
      quickFilter,
      search,
      page,
    ],
    queryFn: () =>
      api.rollouts(activeRunId, {
        step: effectiveSampleStep,
        outcome: outcome || undefined,
        group_id: effectiveSampleGroupId,
        min_reward: quickFilter === "pos" ? 0.0001 : undefined,
        max_reward: quickFilter === "neg" ? 0 : undefined,
        search: search || undefined,
        truncated: quickFilter === "truncated" ? true : undefined,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
    enabled: Boolean(activeRunId) && (mode === "split" || mode === "samples"),
    placeholderData: keepPreviousData,
  });

  const groupsQuery = useQuery({
    queryKey: ["rollout-groups", activeRunId, step, onlyZeroStd],
    queryFn: () =>
      api.rolloutGroups(activeRunId, {
        step: step ? Number(step) : undefined,
        only_zero_std: onlyZeroStd || undefined,
        limit: 200,
      }),
    enabled: Boolean(activeRunId) && (mode === "split" || mode === "groups"),
    placeholderData: keepPreviousData,
  });

  const detailQuery = useQuery({
    queryKey: ["rollout-detail", activeRunId, selectedSample],
    queryFn: () => api.rolloutDetail(activeRunId, selectedSample!),
    enabled: Boolean(activeRunId) && selectedSample !== null,
  });

  const visibleItems = useMemo(() => {
    return rolloutsQuery.data?.items || [];
  }, [rolloutsQuery.data]);

  const allGroups = groupsQuery.data?.groups || [];
  const filteredGroups = useMemo(() => {
    const q = groupSearch.trim().toLowerCase();
    if (!q) return allGroups;
    return allGroups.filter((g) => {
      const label = `grp ${g.group_id} step ${g.trainer_step ?? ""} ${g.zero_std ? "zero-std" : "active"}`.toLowerCase();
      return label.includes(q) || String(g.group_id).includes(q);
    });
  }, [allGroups, groupSearch]);

  const activeGroupObj: RolloutGroupItem | null = useMemo(() => {
    if (!selectedGroup) return null;
    return (
      allGroups.find(
        (g) => g.group_id === selectedGroup.groupId && (selectedGroup.step === null || g.trainer_step === selectedGroup.step)
      ) || null
    );
  }, [allGroups, selectedGroup]);

  const zeroStdCount = useMemo(() => allGroups.filter((g) => g.zero_std).length, [allGroups]);

  function openSample(sid: number) {
    setSelectedSample(sid);
    setShowRawJson(false);
    setSearchParams({ run: activeRunId, sample: String(sid) });
  }

  function selectGroup(g: SelectedGroupKey | null) {
    setSelectedGroup(g);
    setGroupId(g ? String(g.groupId) : "");
  }

  // Keyboard j/k / Up/Down sample flipping while drawer is open
  useEffect(() => {
    if (selectedSample === null || mode === "groups") return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        setSelectedSample(null);
        setSearchParams({});
        return;
      }
      if (e.key === "j" || e.key === "ArrowDown" || e.key === "k" || e.key === "ArrowUp") {
        const idx = visibleItems.findIndex((it) => it.sample_id === selectedSample);
        if (idx === -1) return;
        e.preventDefault();
        const nextIdx =
          e.key === "j" || e.key === "ArrowDown"
            ? Math.min(visibleItems.length - 1, idx + 1)
            : Math.max(0, idx - 1);
        if (nextIdx !== idx) openSample(visibleItems[nextIdx].sample_id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedSample, mode, visibleItems]);

  const total = rolloutsQuery.data?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const steps = rolloutsQuery.data?.steps || [];

  const pageStats = useMemo(() => {
    const n = visibleItems.length;
    if (n === 0) return { truncPct: 0, posPct: 0, avgTok: 0 };
    const trunc = visibleItems.filter((x) => x.truncated).length;
    const pos = visibleItems.filter((x) => (x.reward ?? 0) > 0).length;
    const toks = visibleItems.map((x) => x.response_tokens).filter((v): v is number => typeof v === "number");
    const avgTok = toks.length ? toks.reduce((a, b) => a + b, 0) / toks.length : 0;
    return { truncPct: (trunc / n) * 100, posPct: (pos / n) * 100, avgTok };
  }, [visibleItems]);

  const exportStepParam =
    effectiveSampleStep !== undefined ? String(effectiveSampleStep) : step || undefined;

  const renderSampleCards = (narrowRail: boolean) => (
    <div className={narrowRail ? "space-y-1.5" : "space-y-2"}>
      {visibleItems.map((item) => {
        const selected = selectedSample === item.sample_id;
        const positive = (item.reward ?? 0) > 0;
        return (
          <div
            key={`${item.record_id}-${item.sample_id}`}
            data-testid={`sample-card-${item.sample_id}`}
            onClick={() => openSample(item.sample_id)}
            className={`surface-panel ${narrowRail ? "p-2.5" : "p-3.5"} cursor-pointer transition-colors hover:border-[var(--border-strong)] ${
              selected ? "border-[var(--ink-primary)] bg-[var(--bg-active)]" : ""
            }`}
          >
            <div className={`flex flex-wrap items-center justify-between gap-1.5 ${narrowRail ? "mb-1.5" : "mb-2"}`}>
              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                <span className="mono text-[12px] font-semibold">#{item.sample_id}</span>
                {item.group_id !== null && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      selectGroup({ step: item.trainer_step, groupId: item.group_id! });
                      if (mode === "groups") setMode("split");
                    }}
                    title="Filter to this GRPO group"
                    className="mono rounded-[2px] border border-[var(--border-subtle)] px-1 py-0.5 text-[10px] text-[var(--ink-muted)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)] cursor-pointer"
                  >
                    g{item.group_id}
                  </button>
                )}
                {item.trainer_step !== null && (
                  <span className="mono text-[10px] text-[var(--ink-muted)]">s{item.trainer_step}</span>
                )}
                {!narrowRail && item.weight_version && (
                  <span className="mono rounded-[2px] bg-[var(--bg-rail)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                    {item.weight_version}
                  </span>
                )}
                {(item.agent_step_count ?? 0) > 0 && (
                  <span className="inline-flex items-center gap-1 mono rounded-[2px] border border-[var(--accent-sky)]/35 bg-[var(--accent-sky)]/10 px-1 py-0.5 text-[10px] text-[var(--accent-sky)]">
                    <Wrench className="h-2.5 w-2.5" />
                    {item.agent_step_count}
                  </span>
                )}
                {item.truncated && (
                  <span className="inline-flex items-center gap-0.5 rounded-[2px] border border-[var(--accent-red)]/40 bg-[var(--accent-red)]/10 px-1 py-0.5 text-[9px] font-medium text-[var(--accent-red)]">
                    <AlertTriangle className="h-2.5 w-2.5" /> {narrowRail ? "TRUNC" : "TRUNCATED"}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2 mono text-[11px] shrink-0">
                {!narrowRail && (
                  <span className="text-[var(--ink-muted)]">
                    {item.prompt_tokens ?? "—"} + {item.response_tokens ?? "—"} tok
                  </span>
                )}
                <span
                  className={`inline-flex items-center gap-1 rounded-[3px] px-1.5 py-0.5 font-medium ${
                    positive
                      ? "bg-[var(--accent-emerald)]/15 text-[var(--accent-emerald)]"
                      : "bg-[var(--bg-rail)] text-[var(--ink-secondary)]"
                  }`}
                >
                  {positive && <CheckCircle2 className="h-3 w-3" />}
                  {narrowRail ? fmtNum(item.reward, 2) : `r = ${fmtNum(item.reward, 3)}`}
                </span>
              </div>
            </div>

            {narrowRail ? (
              <div className="space-y-1 text-[11px]">
                <div className="line-clamp-1 text-[var(--ink-muted)] break-words">
                  {cleanPreviewText(item.prompt_preview, 180)}
                </div>
                <div className="line-clamp-2 text-[var(--ink-primary)] break-words leading-snug">
                  {cleanPreviewText(item.response_preview, 220)}
                </div>
                <div className="mono text-[10px] text-[var(--ink-muted)]">
                  {item.prompt_tokens ?? "—"} + {item.response_tokens ?? "—"} tok
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5 text-[12px]">
                <div className="min-w-0">
                  <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-0.5">Prompt</div>
                  <div className="line-clamp-2 text-[var(--ink-secondary)] break-words">{cleanPreviewText(item.prompt_preview, 180)}</div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-0.5">Response</div>
                  <div className="line-clamp-2 text-[var(--ink-primary)] break-words">{cleanPreviewText(item.response_preview, 220)}</div>
                </div>
              </div>
            )}
          </div>
        );
      })}
      {!rolloutsQuery.isLoading && visibleItems.length === 0 && (
        <div className="surface-panel p-8 text-center text-[12px] text-[var(--ink-muted)]">
          No terminal samples match the current filter.
        </div>
      )}
    </div>
  );

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      {/* Top Unified Header */}
      <div className="shrink-0 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-5 py-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h1 className="page-title">Rollouts &amp; GRPO Groups</h1>
            <p className="page-subtitle">
              Inspect GRPO groups and terminal samples side-by-side · use <kbd className="kbd-chip">j</kbd>/<kbd className="kbd-chip">k</kbd> to step through samples
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={step}
              onChange={(e) => {
                setStep(e.target.value);
                setSelectedGroup(null);
              }}
              aria-label="Filter by step"
              className="input-field mono w-[120px]"
            >
              <option value="">All steps</option>
              {steps.map((s) => (
                <option key={s} value={String(s)}>
                  step {s}
                </option>
              ))}
            </select>

            {activeRunId && (
              <div className="flex items-center gap-1">
                <a
                  href={api.slimeDebugExportUrl(activeRunId, { step: exportStepParam, format: "pt" })}
                  download
                  title="Export rollout data compatible with slime --load-debug-rollout-data (.pt)"
                  className="btn-outline text-[11px]"
                >
                  <Download className="h-3 w-3" />
                  Export Debug .pt
                </a>
                <a
                  href={api.slimeDebugExportUrl(activeRunId, { step: exportStepParam, format: "json" })}
                  download
                  title="Export rollout data as JSON"
                  className="btn-outline mono text-[11px] px-2"
                >
                  .json
                </a>
              </div>
            )}

            <div className="segmented">
              <button
                type="button"
                data-active={mode === "split"}
                onClick={() => setMode("split")}
                className="segmented-item inline-flex items-center gap-1"
                title="Dual-pane: GRPO Groups + Samples"
              >
                <Columns2 className="h-3 w-3" />
                Split
              </button>
              <button
                type="button"
                data-active={mode === "samples"}
                onClick={() => setMode("samples")}
                className="segmented-item"
              >
                Samples
              </button>
              <button
                type="button"
                data-active={mode === "groups"}
                onClick={() => setMode("groups")}
                className="segmented-item"
              >
                Groups
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Main Content Area: Dual-Pane (Split) or Single-Pane + Right Detail Drawer */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left GRPO Groups Pane (in Split mode) */}
        {mode === "split" && (
          <section
            data-testid="rollouts-groups-pane"
            className={`${
              selectedSample !== null ? "w-[215px] xl:w-[236px]" : "w-[300px] xl:w-[340px]"
            } shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-rail)]/30 flex flex-col min-h-0 overflow-hidden`}
          >
            {/* Groups Pane Header */}
            <div className="shrink-0 border-b border-[var(--border-subtle)] px-3 py-2.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Layers className="h-3.5 w-3.5 text-[var(--ink-muted)] shrink-0" />
                  <span className="section-label truncate">GRPO Groups</span>
                  <span className="mono rounded-[2px] bg-[var(--bg-surface)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)]">
                    {filteredGroups.length}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setOnlyZeroStd((v) => !v)}
                  data-active={onlyZeroStd}
                  title="Show only zero-std reward groups"
                  className={`inline-flex items-center gap-1 rounded-[3px] border px-1.5 py-0.5 mono text-[10px] cursor-pointer transition-colors ${
                    onlyZeroStd
                      ? "border-[var(--accent-amber)]/60 bg-[var(--accent-amber)]/15 text-[var(--accent-amber)] font-medium"
                      : "border-[var(--border-subtle)] text-[var(--ink-muted)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  Zero-std{zeroStdCount > 0 && !onlyZeroStd ? ` (${zeroStdCount})` : ""}
                </button>
              </div>
              <SearchInput
                value={groupSearch}
                onChange={setGroupSearch}
                placeholder="Filter group # / step…"
                className="w-full"
              />
            </div>

            {/* Groups Scrollable List */}
            <div className="flex-1 overflow-y-auto p-2.5 space-y-1.5">
              {/* All Samples Entry */}
              <button
                type="button"
                data-testid="group-card-all"
                onClick={() => selectGroup(null)}
                className={`w-full text-left rounded-[4px] border px-2.5 py-2 transition-colors cursor-pointer ${
                  selectedGroup === null && !groupId
                    ? "border-[var(--ink-primary)] bg-[var(--bg-active)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-surface)]/70 hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]/60"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-[var(--ink-primary)]">All Groups</span>
                  <span className="mono text-[10px] text-[var(--ink-muted)]">
                    {step ? `step ${step}` : "all steps"}
                  </span>
                </div>
                <div className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                  Show all samples across {allGroups.length} groups
                </div>
              </button>

              {groupsQuery.isLoading && allGroups.length === 0 ? (
                <div className="p-4 text-center text-[12px] text-[var(--ink-muted)]">Loading groups…</div>
              ) : filteredGroups.length === 0 ? (
                <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 p-4 text-center text-[11px] text-[var(--ink-muted)]">
                  No GRPO groups match current filter.
                </div>
              ) : (
                filteredGroups.map((g) => {
                  const isActive =
                    selectedGroup !== null &&
                    selectedGroup.groupId === g.group_id &&
                    (selectedGroup.step === null || selectedGroup.step === g.trainer_step);
                  return (
                    <button
                      key={`${g.trainer_step}-${g.group_id}`}
                      type="button"
                      data-testid={`group-card-${g.trainer_step ?? "none"}-${g.group_id}`}
                      data-active={isActive ? "true" : "false"}
                      onClick={() =>
                        selectGroup(
                          isActive
                            ? null
                            : { step: g.trainer_step, groupId: g.group_id }
                        )
                      }
                      className={`w-full text-left rounded-[4px] border px-2.5 py-2 transition-colors cursor-pointer ${
                        isActive
                          ? "border-[var(--ink-primary)] bg-[var(--bg-active)]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]/50"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="mono text-[12px] font-semibold text-[var(--ink-primary)]">
                            grp {g.group_id}
                          </span>
                          <span className="mono text-[10px] text-[var(--ink-muted)]">
                            s{g.trainer_step ?? "—"}
                          </span>
                          <span className="mono text-[10px] text-[var(--ink-muted)]">n={g.size}</span>
                        </div>
                        {g.zero_std ? (
                          <span className="mono shrink-0 rounded-[2px] border border-[var(--accent-amber)]/40 bg-[var(--accent-amber)]/10 px-1 py-0.5 text-[9px] font-medium text-[var(--accent-amber)]">
                            ZERO-STD
                          </span>
                        ) : (
                          <span className="mono shrink-0 rounded-[2px] bg-[var(--accent-emerald)]/12 px-1 py-0.5 text-[9px] font-medium text-[var(--accent-emerald)]">
                            ACTIVE
                          </span>
                        )}
                      </div>

                      <div className="mt-1.5 flex items-center justify-between gap-2 mono text-[11px]">
                        <span className="text-[var(--ink-primary)]">
                          μ <b className="font-medium">{fmtNum(g.mean_reward, 3)}</b>
                          <span className="text-[var(--ink-muted)]"> · σ {fmtNum(g.std_reward, 3)}</span>
                        </span>
                        <span className="text-[10px] text-[var(--ink-muted)]">
                          {fmtNum(g.avg_response_tokens, 0)}t
                        </span>
                      </div>

                      <div className="mt-0.5 flex items-center justify-between mono text-[10px] text-[var(--ink-muted)]">
                        <span>
                          {fmtNum(g.min_reward, 2)} → {fmtNum(g.max_reward, 2)}
                        </span>
                        <span>
                          max {g.max_response_tokens ?? "—"}t
                        </span>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </section>
        )}

        {/* Middle/Main Samples Pane (narrow rail when Detail is open so Response Detail takes main space) */}
        {mode !== "groups" ? (
          <section
            data-testid="rollouts-samples-pane"
            className={`${
              selectedSample !== null
                ? mode === "split"
                  ? "w-[275px] xl:w-[305px] 2xl:w-[330px] shrink-0"
                  : "w-[320px] xl:w-[360px] shrink-0"
                : "flex-1 min-w-0"
            } flex flex-col min-h-0 overflow-hidden`}
          >
            {/* Samples Filter Bar & KPI Strip */}
            <div className={`shrink-0 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] ${selectedSample !== null ? "px-3 py-2 space-y-1.5" : "px-5 py-2.5 space-y-2"}`}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  {selectedGroup !== null && (
                    <span
                      data-testid="active-group-badge"
                      className="inline-flex h-[28px] items-center gap-1.5 rounded-[4px] border border-[var(--ink-primary)]/40 bg-[var(--bg-active)] px-2 mono text-[11px] font-medium text-[var(--ink-primary)]"
                    >
                      <span>
                        {selectedGroup.step !== null ? `step ${selectedGroup.step} · ` : ""}grp {selectedGroup.groupId}
                      </span>
                      <button
                        type="button"
                        onClick={() => selectGroup(null)}
                        aria-label="Clear selected group"
                        className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  )}

                  <select value={outcome} onChange={(e) => setOutcome(e.target.value)} className="input-field w-[118px]">
                    <option value="">All outcomes</option>
                    <option value="kept">kept</option>
                    <option value="discarded">discarded</option>
                    <option value="cancelled">cancelled</option>
                    <option value="eval">eval</option>
                  </select>

                  <div className="segmented">
                    {(
                      [
                        ["all", "All"],
                        ["truncated", "Truncated"],
                        ["pos", "Reward > 0"],
                        ["neg", "Reward ≤ 0"],
                      ] as const
                    ).map(([id, lbl]) => (
                      <button
                        key={id}
                        type="button"
                        data-active={quickFilter === id}
                        onClick={() => setQuickFilter(id)}
                        className="segmented-item"
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>

                  {mode === "samples" && (
                    <input
                      value={groupId}
                      onChange={(e) => {
                        setGroupId(e.target.value);
                        setSelectedGroup(null);
                      }}
                      placeholder="Grp…"
                      className="input-field mono w-[78px]"
                    />
                  )}

                  <SearchInput
                    value={search}
                    onChange={setSearch}
                    placeholder="Search prompt / response…"
                    className={selectedSample !== null ? "w-full" : "min-w-[180px] flex-1 max-w-[260px]"}
                  />
                </div>

                {total > 0 && (
                  <div className="flex items-center gap-1.5 mono text-[11px] text-[var(--ink-muted)] shrink-0">
                    <span>
                      {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, total)} of {fmtInt(total)}
                    </span>
                    <button
                      type="button"
                      disabled={page <= 0}
                      onClick={() => setPage((p) => Math.max(0, p - 1))}
                      aria-label="Previous page"
                      className="btn-outline btn-icon-sm"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      disabled={page + 1 >= totalPages}
                      onClick={() => setPage((p) => p + 1)}
                      aria-label="Next page"
                      className="btn-outline btn-icon-sm"
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}
              </div>

              {visibleItems.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] mono text-[var(--ink-muted)]">
                  <span>
                    Shown: <b className="text-[var(--ink-primary)] font-medium">{visibleItems.length}</b>
                  </span>
                  <span>
                    Positive Reward: <b className="text-[var(--accent-emerald)] font-medium">{pageStats.posPct.toFixed(1)}%</b>
                  </span>
                  <span>
                    Truncated:{" "}
                    <b className={`font-medium ${pageStats.truncPct > 30 ? "text-[var(--accent-red)]" : "text-[var(--ink-primary)]"}`}>
                      {pageStats.truncPct.toFixed(1)}%
                    </b>
                  </span>
                  <span>
                    Avg Resp Tokens: <b className="text-[var(--ink-primary)] font-medium">{pageStats.avgTok.toFixed(0)}</b>
                  </span>
                  {activeGroupObj && (
                    <span className="text-[var(--ink-secondary)]">
                      Group μ=<b className="text-[var(--ink-primary)] font-medium">{fmtNum(activeGroupObj.mean_reward, 3)}</b> · σ=
                      <b className="text-[var(--ink-primary)] font-medium">{fmtNum(activeGroupObj.std_reward, 3)}</b> (
                      {fmtNum(activeGroupObj.min_reward, 2)}→{fmtNum(activeGroupObj.max_reward, 2)})
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Samples Scrollable List */}
            <div className={`flex-1 overflow-y-auto ${selectedSample !== null ? "p-2.5" : "p-5"}`}>
              {renderSampleCards(selectedSample !== null)}
            </div>
          </section>
        ) : (
          /* Full-Width Groups Table Mode */
          <section className="flex-1 overflow-y-auto p-6 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div
                  onClick={() => setOnlyZeroStd((v) => !v)}
                  className="flex items-center gap-2 btn-outline cursor-pointer select-none"
                >
                  <Checkbox
                    ariaLabel="Only zero-std groups"
                    checked={onlyZeroStd}
                    onChange={() => setOnlyZeroStd((v) => !v)}
                  />
                  <span>Only zero-std groups</span>
                </div>
                <SearchInput
                  value={groupSearch}
                  onChange={setGroupSearch}
                  placeholder="Filter group # / step…"
                  className="w-[200px]"
                />
              </div>
              <span className="mono text-[11px] text-[var(--ink-muted)]">
                {filteredGroups.length} groups · click any row to inspect in Split view
              </span>
            </div>

            <div className="surface-panel overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <th className="px-3 py-2.5">Step</th>
                    <th className="px-3 py-2.5">Group</th>
                    <th className="px-3 py-2.5 text-right">Size</th>
                    <th className="px-3 py-2.5 text-right">Mean Reward</th>
                    <th className="px-3 py-2.5 text-right">Std</th>
                    <th className="px-3 py-2.5">Spread</th>
                    <th className="px-3 py-2.5 text-right">Avg / Max Tok</th>
                    <th className="px-3 py-2.5">Signal</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {filteredGroups.map((g) => (
                    <tr
                      key={`${g.trainer_step}-${g.group_id}`}
                      onClick={() => {
                        setMode("split");
                        selectGroup({ step: g.trainer_step, groupId: g.group_id });
                      }}
                      className="cursor-pointer hover:bg-[var(--bg-hover)]"
                    >
                      <td className="mono px-3 py-2.5 text-[12px]">{g.trainer_step ?? "—"}</td>
                      <td className="mono px-3 py-2.5 text-[12px] font-medium">grp {g.group_id}</td>
                      <td className="mono px-3 py-2.5 text-right text-[12px]">{g.size}</td>
                      <td className="mono px-3 py-2.5 text-right text-[12px]">{fmtNum(g.mean_reward, 3)}</td>
                      <td className="mono px-3 py-2.5 text-right text-[12px]">{fmtNum(g.std_reward, 3)}</td>
                      <td className="mono px-3 py-2.5 text-[12px] text-[var(--ink-muted)]">
                        {fmtNum(g.min_reward, 2)} → {fmtNum(g.max_reward, 2)}
                      </td>
                      <td className="mono px-3 py-2.5 text-right text-[12px]">
                        {fmtNum(g.avg_response_tokens, 1)} / {g.max_response_tokens ?? "—"}
                      </td>
                      <td className="px-3 py-2.5">
                        {g.zero_std ? (
                          <span className="mono rounded-[2px] border border-[var(--accent-amber)]/40 bg-[var(--accent-amber)]/10 px-1.5 py-0.5 text-[10px] text-[var(--accent-amber)]">
                            ZERO-STD
                          </span>
                        ) : (
                          <span className="mono text-[10px] text-[var(--accent-emerald)]">ACTIVE</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* Primary Response Detail Workspace (flex-1 takes remaining space!) */}
        {selectedSample !== null && (
          <aside
            data-testid="rollout-detail-drawer"
            className="flex-1 min-w-[420px] border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col overflow-hidden"
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-2.5">
              <div className="flex items-center gap-2">
                <span className="mono text-[13px] font-semibold">Sample #{selectedSample}</span>
                {detailQuery.data?.terminal && (
                  <span className="mono text-[11px] text-[var(--ink-muted)]">
                    step {String(detailQuery.data.terminal.trainer_step ?? "—")}
                  </span>
                )}
                <span className="hidden sm:inline text-[11px] text-[var(--ink-muted)]">
                  (<kbd className="kbd-chip">j</kbd>/<kbd className="kbd-chip">k</kbd>)
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-active={showRawJson}
                  onClick={() => setShowRawJson((v) => !v)}
                  className="btn-outline btn-sm"
                >
                  <Code2 className="h-3.5 w-3.5" /> JSON
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedSample(null);
                    setSearchParams({});
                  }}
                  aria-label="Close detail drawer"
                  className="btn-outline btn-icon-sm"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-4">
              {detailQuery.isLoading ? (
                <div className="text-[12px] text-[var(--ink-muted)]">Loading sample detail…</div>
              ) : !detailQuery.data ? (
                <div className="text-[12px] text-[var(--ink-muted)]">Sample not found.</div>
              ) : showRawJson ? (
                <div className="space-y-2">
                  <div className="flex justify-end">
                    <CopyButton text={JSON.stringify(detailQuery.data, null, 2)} label="Copy JSON" />
                  </div>
                  <pre className="mono overflow-x-auto rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)] p-3 text-[11px] leading-relaxed">
                    {JSON.stringify(detailQuery.data, null, 2)}
                  </pre>
                </div>
              ) : (
                <>
                  {/* Sibling Strip */}
                  {detailQuery.data.siblings.length > 1 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-1.5">
                        Group Siblings ({detailQuery.data.siblings.length})
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {detailQuery.data.siblings.map((sib) => (
                          <button
                            key={sib.sample_id}
                            type="button"
                            onClick={() => openSample(sib.sample_id)}
                            className={`inline-flex h-6 items-center mono rounded-[3px] border px-2 text-[11px] leading-none cursor-pointer ${
                              sib.sample_id === selectedSample
                                ? "border-[var(--ink-primary)] bg-[var(--bg-active)] font-semibold"
                                : "border-[var(--border-subtle)] hover:bg-[var(--bg-hover)]"
                            }`}
                          >
                            #{sib.sample_id} · r={fmtNum(sib.reward, 2)}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Advantage & Reward Facts */}
                  {detailQuery.data.advantage_summary && (
                    <div className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/60 p-3">
                      <div className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mb-2">
                        Aggregated Advantage Fact (DP/CP)
                      </div>
                      <div className="grid grid-cols-4 gap-2 mono text-[12px]">
                        <div>
                          <div className="text-[10px] text-[var(--ink-muted)]">mean</div>
                          <div>{fmtNum(detailQuery.data.advantage_summary.mean, 4)}</div>
                        </div>
                        <div>
                          <div className="text-[10px] text-[var(--ink-muted)]">std</div>
                          <div>{fmtNum(detailQuery.data.advantage_summary.std, 4)}</div>
                        </div>
                        <div>
                          <div className="text-[10px] text-[var(--ink-muted)]">min..max</div>
                          <div>
                            {fmtNum(detailQuery.data.advantage_summary.min, 2)}..{fmtNum(detailQuery.data.advantage_summary.max, 2)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-[var(--ink-muted)]">tokens</div>
                          <div>{detailQuery.data.advantage_summary.masked_count}</div>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Custom Extension Facts */}
                  {detailQuery.data.custom_facts.length > 0 && (
                    <div className="rounded-[4px] border border-[var(--accent-violet)]/35 bg-[var(--accent-violet)]/5 p-3 space-y-1.5">
                      <div className="text-[10px] uppercase tracking-wider text-[var(--accent-violet)] font-medium">
                        Extension Facts ({detailQuery.data.custom_facts.length})
                      </div>
                      {detailQuery.data.custom_facts.map((cf, i) => (
                        <pre key={i} className="mono text-[11px] overflow-x-auto text-[var(--ink-secondary)]">
                          {JSON.stringify(cf, null, 2)}
                        </pre>
                      ))}
                    </div>
                  )}

                  {/* Multi-Turn Agent / Tool / Sandbox Trace */}
                  {(detailQuery.data.agent_steps?.length ?? 0) > 0 && (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="inline-flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[var(--ink-secondary)]">
                          <Wrench className="h-3 w-3 text-[var(--accent-sky)]" />
                          Agent Turns &amp; Tool / Sandbox Trace ({detailQuery.data.agent_steps!.length})
                        </span>
                      </div>
                      <div className="space-y-2">
                        {detailQuery.data.agent_steps!.map((st, idx) => {
                          const isErr = st.status === "error";
                          const isTimeout = st.status === "timeout";
                          const badgeCls = isErr
                            ? "bg-[var(--accent-red)]/15 text-[var(--accent-red-ink)] border-[var(--accent-red)]/35"
                            : isTimeout
                              ? "bg-[var(--accent-amber)]/15 text-[var(--accent-amber)] border-[var(--accent-amber)]/35"
                              : "bg-[var(--accent-emerald)]/15 text-[var(--accent-emerald-ink)] border-[var(--accent-emerald)]/35";
                          return (
                            <div
                              key={`${st.turn_index}-${st.tool_name}-${idx}`}
                              className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-rail)]/55 p-2.5 space-y-2"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <span className="mono rounded-[2px] bg-[var(--bg-active)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--ink-primary)]">
                                    T{st.turn_index + 1}
                                  </span>
                                  <span className="mono rounded-[2px] border border-[var(--border-subtle)] px-1 py-0.5 text-[10px] uppercase text-[var(--ink-muted)]">
                                    {st.step_kind}
                                  </span>
                                  <span className="mono text-[12px] font-medium text-[var(--ink-primary)] truncate">
                                    {st.tool_name || st.step_kind}
                                  </span>
                                </div>
                                <div className="flex items-center gap-1.5 mono text-[11px] shrink-0">
                                  {st.duration_ms !== null && (
                                    <span className="text-[var(--ink-secondary)]">{st.duration_ms.toFixed(0)} ms</span>
                                  )}
                                  {st.queue_ms !== null && st.queue_ms > 0 && (
                                    <span className="text-[var(--ink-muted)]">(+{st.queue_ms.toFixed(0)}ms q)</span>
                                  )}
                                  {st.step_reward !== null && (
                                    <span className="text-[var(--accent-emerald-ink)]">r={fmtNum(st.step_reward, 2)}</span>
                                  )}
                                  <span className={`rounded-[2px] border px-1.5 py-0.5 text-[10px] uppercase font-semibold ${badgeCls}`}>
                                    {st.status}
                                  </span>
                                </div>
                              </div>
                              {st.arguments && (
                                <div>
                                  <div className="flex items-center justify-between mb-0.5">
                                    <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Input</span>
                                    <CopyButton text={st.arguments} label="Copy" />
                                  </div>
                                  <pre className="mono whitespace-pre-wrap break-words rounded-[3px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 text-[11px] text-[var(--ink-secondary)] max-h-[140px] overflow-y-auto">
                                    {st.arguments}
                                  </pre>
                                </div>
                              )}
                              {st.output && (
                                <div>
                                  <div className="flex items-center justify-between mb-0.5">
                                    <span className="text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">Output</span>
                                    <CopyButton text={st.output} label="Copy" />
                                  </div>
                                  <pre className="mono whitespace-pre-wrap break-words rounded-[3px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 text-[11px] text-[var(--ink-primary)] max-h-[180px] overflow-y-auto">
                                    {st.output}
                                  </pre>
                                </div>
                              )}
                              {st.error && (
                                <div className="mono rounded-[3px] border border-[var(--accent-red)]/35 bg-[var(--accent-red)]/10 px-2 py-1.5 text-[11px] text-[var(--accent-red-ink)] break-words">
                                  {st.error}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <ConversationBlocksView
                    key={`${activeRunId}:${detailQuery.data.sample_id}`}
                    prompt={String(detailQuery.data.terminal?.prompt || "")}
                    response={String(detailQuery.data.terminal?.response || "")}
                    messages={detailQuery.data.terminal?.messages}
                    segments={detailQuery.data.segments}
                  />
                </>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
