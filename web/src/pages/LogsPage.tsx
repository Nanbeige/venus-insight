import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowDownWideNarrow,
  ArrowUpNarrowWide,
  ChevronDown,
  ChevronRight,
  ScrollText,
  X,
} from "lucide-react";
import { api, type LogEntry } from "@/lib/api";
import { SearchInput } from "@/components/SearchInput";

interface LogsPageProps {
  activeRunId: string;
}

const LEVELS = ["ERROR", "WARNING", "INFO", "DEBUG"] as const;

const LEVEL_STYLES: Record<string, string> = {
  CRITICAL: "border-rose-500/40 bg-rose-500/15 text-rose-400",
  ERROR: "border-rose-500/35 bg-rose-500/12 text-rose-400",
  WARNING: "border-amber-500/35 bg-amber-500/12 text-amber-400",
  INFO: "border-sky-500/30 bg-sky-500/10 text-sky-400",
  DEBUG: "border-[var(--border)] bg-[var(--bg-rail)] text-[var(--ink-muted)]",
};

function formatTime(ts: number): string {
  if (!Number.isFinite(ts) || ts <= 0) return "—";
  const d = new Date(ts * 1000);
  return d.toISOString().slice(11, 23);
}

function fmtInt(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "0";
  return Math.round(n).toLocaleString("en-US");
}

function LogRow({ entry, expanded, onToggle }: { entry: LogEntry; expanded: boolean; onToggle: () => void }) {
  const hasFields = entry.fields && Object.keys(entry.fields).length > 0;
  const badgeStyle = LEVEL_STYLES[entry.level] || LEVEL_STYLES.INFO;

  return (
    <div className="border-b border-[var(--border)] last:border-b-0">
      <div
        onClick={hasFields ? onToggle : undefined}
        className={`flex items-start gap-2.5 px-3 py-1.5 font-mono text-[12px] leading-relaxed transition-colors ${
          hasFields ? "cursor-pointer hover:bg-[var(--bg-rail)]/70" : "hover:bg-[var(--bg-rail)]/40"
        }`}
      >
        <span className="mt-0.5 w-3.5 shrink-0 text-[var(--ink-muted)]">
          {hasFields ? (expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />) : null}
        </span>
        <span className="w-[88px] shrink-0 text-[11px] tabular-nums text-[var(--ink-muted)]">{formatTime(entry.ts)}</span>
        <span className={`inline-flex w-[64px] shrink-0 justify-center rounded border px-1.5 py-0 text-[10px] font-semibold tracking-wide ${badgeStyle}`}>
          {entry.level}
        </span>
        <span className="shrink-0 rounded bg-[var(--bg-rail)] px-1.5 py-0 text-[11px] text-[var(--ink-muted)]">
          {entry.component}
        </span>
        {entry.step !== null && (
          <span className="shrink-0 rounded bg-[var(--bg-active)] px-1.5 py-0 text-[11px] tabular-nums text-[var(--accent)]">
            s{entry.step}
          </span>
        )}
        {entry.node && (
          <span className="hidden shrink-0 text-[11px] text-[var(--ink-muted)] md:inline">
            {entry.node}
            {entry.rank !== null ? `:r${entry.rank}` : ""}
          </span>
        )}
        <span className="min-w-0 flex-1 break-words text-[var(--ink-primary)]">{entry.message}</span>
        {entry.logger_name && (
          <span className="hidden max-w-[180px] shrink-0 truncate text-[11px] text-[var(--ink-muted)] xl:inline" title={entry.logger_name}>
            {entry.logger_name}
          </span>
        )}
      </div>
      {expanded && hasFields && (
        <div className="border-t border-[var(--border)]/60 bg-[var(--bg-rail)]/60 px-9 py-2">
          <pre className="overflow-x-auto font-mono text-[11px] leading-relaxed text-[var(--ink-muted)]">
            {JSON.stringify(entry.fields, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}

export function LogsPage({ activeRunId }: LogsPageProps) {
  const [level, setLevel] = useState<string>("");
  const [component, setComponent] = useState<string>("");
  const [node, setNode] = useState<string>("");
  const [stepInput, setStepInput] = useState<string>("");
  const [search, setSearch] = useState<string>("");
  const [order, setOrder] = useState<"desc" | "asc">("desc");
  const [limit, setLimit] = useState<number>(200);
  const [expandedKeys, setExpandedKeys] = useState<Record<string, boolean>>({});

  const parsedStep = useMemo(() => {
    const t = stepInput.trim();
    if (!t) return undefined;
    const n = Number(t);
    return Number.isInteger(n) && n >= 0 ? n : undefined;
  }, [stepInput]);

  const facetsQuery = useQuery({
    queryKey: ["log-facets", activeRunId],
    queryFn: () => api.logFacets(activeRunId),
    enabled: !!activeRunId,
  });

  const logsQuery = useQuery({
    queryKey: ["logs", activeRunId, level, component, node, parsedStep, search, order, limit],
    queryFn: () =>
      api.logs(activeRunId, {
        level: level || undefined,
        component: component || undefined,
        node: node || undefined,
        step: parsedStep,
        q: search.trim() || undefined,
        order,
        limit,
        offset: 0,
      }),
    enabled: !!activeRunId,
  });

  const facets = facetsQuery.data;
  const logsData = logsQuery.data;
  const items = logsData?.items || [];
  const totalMatched = logsData?.total ?? 0;
  const totalAll = facets?.total ?? totalMatched;

  const components = useMemo(() => Object.entries(facets?.components || {}), [facets]);
  const nodes = useMemo(() => Object.entries(facets?.nodes || {}), [facets]);
  const hasFilters = Boolean(level || component || node || stepInput.trim() || search.trim());

  function resetFilters() {
    setLevel("");
    setComponent("");
    setNode("");
    setStepInput("");
    setSearch("");
    setLimit(200);
  }

  return (
    <div className="mx-auto flex max-w-[1440px] flex-col gap-4 px-5 py-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <ScrollText className="h-5 w-5 text-[var(--accent)]" />
          <div>
            <h1 className="text-[16px] font-semibold tracking-tight text-[var(--ink-primary)]">Structured Training Logs</h1>
            <p className="text-[12px] text-[var(--ink-muted)]">
              Faceted search across trainer, rollout, serving, reward, and system log streams
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setLevel("")}
            className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
              level === ""
                ? "border-[var(--accent)] bg-[var(--bg-active)] text-[var(--accent)]"
                : "border-[var(--border)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            ALL <span className="ml-1 tabular-nums opacity-80">{fmtInt(totalAll)}</span>
          </button>
          {LEVELS.map((lvl) => {
            const count = (facets?.levels?.[lvl] || 0) + (lvl === "ERROR" ? facets?.levels?.CRITICAL || 0 : 0);
            const active = level === lvl;
            return (
              <button
                key={lvl}
                type="button"
                onClick={() => setLevel(active ? "" : lvl)}
                className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  active
                    ? LEVEL_STYLES[lvl]
                    : "border-[var(--border)] bg-[var(--bg-surface)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {lvl} <span className="ml-1 tabular-nums opacity-80">{fmtInt(count)}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--bg-surface)] p-3">
        <div className="min-w-[220px] flex-1">
          <SearchInput
            value={search}
            onChange={setSearch}
            placeholder="Search log message, logger, or JSON fields…"
          />
        </div>

        <select
          value={component}
          onChange={(e) => setComponent(e.target.value)}
          aria-label="Filter by component"
          className="h-8 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
        >
          <option value="">All components ({components.length})</option>
          {components.map(([name, cnt]) => (
            <option key={name} value={name}>
              {name} ({fmtInt(cnt)})
            </option>
          ))}
        </select>

        <select
          value={node}
          onChange={(e) => setNode(e.target.value)}
          aria-label="Filter by node"
          className="h-8 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
        >
          <option value="">All nodes ({nodes.length})</option>
          {nodes.map(([name, cnt]) => (
            <option key={name} value={name}>
              {name} ({fmtInt(cnt)})
            </option>
          ))}
        </select>

        <input
          type="text"
          inputMode="numeric"
          value={stepInput}
          onChange={(e) => setStepInput(e.target.value)}
          placeholder="Step"
          aria-label="Filter by step"
          className="h-8 w-20 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[12px] tabular-nums text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
        />

        <button
          type="button"
          onClick={() => setOrder((o) => (o === "desc" ? "asc" : "desc"))}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-2.5 text-[12px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
        >
          {order === "desc" ? <ArrowDownWideNarrow className="h-3.5 w-3.5" /> : <ArrowUpNarrowWide className="h-3.5 w-3.5" />}
          {order === "desc" ? "Newest" : "Oldest"}
        </button>

        {hasFilters && (
          <button
            type="button"
            onClick={resetFilters}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-[var(--border)] px-2.5 text-[12px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-3.5 w-3.5" /> Clear
          </button>
        )}
      </div>

      {/* Log Stream */}
      <div className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-surface)]">
        <div className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--bg-rail)]/50 px-3 py-2 text-[11px] text-[var(--ink-muted)]">
          <span>
            Showing <strong className="tabular-nums text-[var(--ink-primary)]">{fmtInt(items.length)}</strong> of{" "}
            <strong className="tabular-nums text-[var(--ink-primary)]">{fmtInt(totalMatched)}</strong> matching entries
          </span>
          <span className="font-mono text-[11px] text-[var(--ink-muted)]">Click any row with chevron to inspect structured fields</span>
        </div>

        {logsQuery.isLoading ? (
          <div className="px-4 py-12 text-center text-[13px] text-[var(--ink-muted)]">Loading structured logs…</div>
        ) : items.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <p className="text-[13px] font-medium text-[var(--ink-primary)]">
              {hasFilters ? "No logs match the current filters" : "No structured logs recorded for this run"}
            </p>
            <p className="mt-1.5 text-[12px] text-[var(--ink-muted)]">
              {hasFilters
                ? "Try clearing level, component, node, step, or search filters."
                : "Emit logs with client.log(...) or bridge Python logging via client.attach_logging_handler()."}
            </p>
          </div>
        ) : (
          <div>
            {items.map((entry, idx) => {
              const key = `${entry.ts}:${entry.sequence}:${idx}`;
              return (
                <LogRow
                  key={key}
                  entry={entry}
                  expanded={!!expandedKeys[key]}
                  onToggle={() => setExpandedKeys((prev) => ({ ...prev, [key]: !prev[key] }))}
                />
              );
            })}
          </div>
        )}

        {items.length < totalMatched && (
          <div className="flex items-center justify-center gap-2 border-t border-[var(--border)] bg-[var(--bg-rail)]/40 px-3 py-2.5">
            <button
              type="button"
              onClick={() => setLimit((n) => Math.min(2000, n + 200))}
              className="rounded-md border border-[var(--border)] bg-[var(--bg-canvas)] px-3 py-1 text-[12px] font-medium text-[var(--ink-primary)] hover:border-[var(--accent)]"
            >
              Load +200 more ({fmtInt(items.length)} / {fmtInt(totalMatched)})
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
