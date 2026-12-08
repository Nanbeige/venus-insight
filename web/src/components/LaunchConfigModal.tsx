import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Check, Copy, Download, GitBranch, Search, SlidersHorizontal, Terminal, X } from "lucide-react";
import { api } from "@/lib/api";

function flattenEntries(obj: Record<string, unknown>, prefix = ""): [string, string][] {
  const out: [string, string][] = [];
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === "object" && !Array.isArray(v)) {
      const nested = flattenEntries(v as Record<string, unknown>, key);
      if (nested.length > 0) {
        out.push(...nested);
      } else {
        out.push([key, "{}"]);
      }
    } else if (Array.isArray(v)) {
      out.push([key, JSON.stringify(v)]);
    } else {
      out.push([key, v === null || v === undefined ? "null" : String(v)]);
    }
  }
  return out;
}

export function LaunchConfigModal({
  runId,
  open,
  onClose,
}: {
  runId: string;
  open: boolean;
  onClose: () => void;
}) {
  const [search, setSearch] = useState("");
  const [tab, setTab] = useState<"args" | "env" | "raw">("args");
  const [copied, setCopied] = useState<string | null>(null);

  const cfgQuery = useQuery({
    queryKey: ["run-config", runId],
    queryFn: () => api.runConfig(runId),
    enabled: open && Boolean(runId),
  });

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const data = cfgQuery.data;

  const flatArgs = useMemo(() => {
    if (!data?.launch_args) return [];
    const all = flattenEntries(data.launch_args);
    all.sort((a, b) => a[0].localeCompare(b[0]));
    const q = search.trim().toLowerCase();
    if (!q) return all;
    return all.filter(([k, v]) => k.toLowerCase().includes(q) || v.toLowerCase().includes(q));
  }, [data, search]);

  const envEntries = useMemo(() => {
    if (!data?.launch_env) return [];
    const all = Object.entries(data.launch_env).sort((a, b) => a[0].localeCompare(b[0]));
    const q = search.trim().toLowerCase();
    if (!q) return all;
    return all.filter(([k, v]) => k.toLowerCase().includes(q) || v.toLowerCase().includes(q));
  }, [data, search]);

  if (!open) return null;

  const doCopy = (label: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopied(label);
    setTimeout(() => setCopied(null), 1500);
  };

  const doDownload = () => {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${runId}_launch_config.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="surface-panel flex max-h-[86vh] w-full max-w-[920px] flex-col overflow-hidden shadow-2xl">
        <div className="flex items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-rail)] px-4 py-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <SlidersHorizontal className="h-4 w-4 text-[var(--accent-sky)] shrink-0" />
            <div className="min-w-0">
              <div className="text-[13px] font-semibold text-[var(--ink-primary)] truncate">
                Launch Configuration · <span className="mono">{runId}</span>
              </div>
              {data && (
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--ink-muted)] mt-0.5">
                  <span className="mono uppercase">{data.framework}</span>
                  {data.model && <span className="mono truncate max-w-[340px]">· {data.model}</span>}
                  {data.runtime?.git?.commit && (
                    <span className="inline-flex items-center gap-1 mono">
                      <GitBranch className="h-3 w-3" />
                      {data.runtime.git.branch ? `${data.runtime.git.branch}@` : ""}
                      {data.runtime.git.commit}
                      {data.runtime.git.dirty ? "*" : ""}
                    </span>
                  )}
                  {data.runtime?.python_version && <span className="mono">· py {data.runtime.python_version}</span>}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {data && (
              <>
                <button
                  type="button"
                  onClick={() => doCopy("json", JSON.stringify(data, null, 2))}
                  className="btn-outline text-[11px]"
                >
                  {copied === "json" ? <Check className="h-3 w-3 text-[var(--accent-emerald)]" /> : <Copy className="h-3 w-3" />}
                  {copied === "json" ? "Copied" : "Copy JSON"}
                </button>
                <button type="button" onClick={doDownload} className="btn-outline text-[11px]">
                  <Download className="h-3 w-3" />
                  JSON
                </button>
              </>
            )}
            <button type="button" onClick={onClose} aria-label="Close config" className="btn-ghost btn-icon-sm">
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {data?.launch_command_str && (
          <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5">
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                <Terminal className="h-3 w-3" /> Launch Command
              </span>
              <button
                type="button"
                onClick={() => doCopy("cmd", data.launch_command_str)}
                className="text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] inline-flex items-center gap-1 cursor-pointer"
              >
                {copied === "cmd" ? <Check className="h-3 w-3 text-[var(--accent-emerald)]" /> : <Copy className="h-3 w-3" />}
                {copied === "cmd" ? "Copied" : "Copy cmd"}
              </button>
            </div>
            <pre className="mono text-[11px] text-[var(--ink-primary)] whitespace-pre-wrap break-all max-h-[72px] overflow-y-auto rounded bg-[var(--bg-rail)] px-2.5 py-1.5 border border-[var(--border-subtle)]">
              {data.launch_command_str}
            </pre>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-2.5 bg-[var(--bg-surface)]">
          <div className="segmented">
            <button type="button" data-active={tab === "args"} onClick={() => setTab("args")} className="segmented-item">
              Parameters ({flatArgs.length})
            </button>
            <button type="button" data-active={tab === "env"} onClick={() => setTab("env")} className="segmented-item">
              Environment ({envEntries.length})
            </button>
            <button type="button" data-active={tab === "raw"} onClick={() => setTab("raw")} className="segmented-item">
              Raw JSON
            </button>
          </div>

          {tab !== "raw" && (
            <div className="relative w-[260px]">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter args (e.g. lr, kl, r3, sglang)..."
                className="input-field w-full pl-8 text-[12px]"
              />
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto bg-[var(--bg-canvas)]">
          {cfgQuery.isLoading ? (
            <div className="p-6 text-[12px] text-[var(--ink-muted)]">Loading launch configuration...</div>
          ) : cfgQuery.isError ? (
            <div className="p-6 text-[12px] text-[var(--accent-red)]">
              Failed to load launch config: {String((cfgQuery.error as Error)?.message || cfgQuery.error)}
            </div>
          ) : tab === "args" ? (
            flatArgs.length === 0 ? (
              <div className="p-6 text-[12px] text-[var(--ink-muted)]">No matching parameters found.</div>
            ) : (
              <table className="w-full border-collapse text-left">
                <thead className="sticky top-0 bg-[var(--bg-rail)] border-b border-[var(--border-subtle)] text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  <tr>
                    <th className="px-4 py-2 w-[42%]">Parameter</th>
                    <th className="px-4 py-2">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] text-[12px]">
                  {flatArgs.map(([k, v]) => (
                    <tr key={k} className="hover:bg-[var(--bg-hover)]/40">
                      <td className="mono px-4 py-1.5 text-[var(--ink-secondary)] break-all align-top">{k}</td>
                      <td className="mono px-4 py-1.5 text-[var(--ink-primary)] break-all align-top">{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          ) : tab === "env" ? (
            envEntries.length === 0 ? (
              <div className="p-6 text-[12px] text-[var(--ink-muted)]">
                No captured environment variables for this run.
              </div>
            ) : (
              <table className="w-full border-collapse text-left">
                <thead className="sticky top-0 bg-[var(--bg-rail)] border-b border-[var(--border-subtle)] text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  <tr>
                    <th className="px-4 py-2 w-[38%]">Variable</th>
                    <th className="px-4 py-2">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] text-[12px]">
                  {envEntries.map(([k, v]) => (
                    <tr key={k} className="hover:bg-[var(--bg-hover)]/40">
                      <td className="mono px-4 py-1.5 text-[var(--ink-secondary)] break-all">{k}</td>
                      <td className="mono px-4 py-1.5 text-[var(--ink-primary)] break-all">{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          ) : (
            <pre className="mono p-4 text-[11px] text-[var(--ink-primary)] whitespace-pre-wrap break-all">
              {JSON.stringify(data, null, 2)}
            </pre>
          )}
        </div>
      </div>
    </div>
  );
}
