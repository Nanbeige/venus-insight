import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  Check,
  ChevronDown,
  Command,
  Cpu,
  GanttChart,
  Layers,
  ScrollText,
  ListChecks,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  SlidersHorizontal,
  Search,
  Sun,
  X,
} from "lucide-react";
import { LaunchConfigModal } from "@/components/LaunchConfigModal";
import { VenusMark } from "@/components/VenusMark";
import { isMacPlatform, modelBasename } from "@/lib/format";
import type { LiveConnectionStatus } from "@/hooks/useLiveSync";
import { colorForRun, type RunSummary } from "@/lib/api";

interface AppShellProps {
  runs: RunSummary[];
  activeRunId: string;
  compareRunIds: string[];
  onSelectRun: (runId: string) => void;
  dark: boolean;
  onToggleDark: () => void;
  liveEnabled: boolean;
  liveStatus: LiveConnectionStatus;
  liveRunDetected: boolean;
  lastUpdateAt: number | null;
  updateCount: number;
  isFetching: boolean;
  onToggleLive: () => void;
  onRefreshNow: () => void;
  children: ReactNode;
}

const NAV_ITEMS = [
  { to: "/", label: "Runs", icon: Layers, exact: true, keyHint: "1" },
  { to: "/metrics", label: "Metrics", icon: Activity, keyHint: "2" },
  { to: "/rollouts", label: "Rollouts", icon: ListChecks, keyHint: "3" },
  { to: "/timeline", label: "Timeline", icon: GanttChart, keyHint: "4" },
  { to: "/fleet", label: "Fleet", icon: Cpu, keyHint: "5" },
  { to: "/logs", label: "Logs", icon: ScrollText, keyHint: "6" },
];

type CmdItem = {
  id: string;
  group: string;
  label: string;
  meta?: string;
  dotColor?: string;
  run: () => void;
};

function isTypingTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

export function AppShell({
  runs,
  activeRunId,
  compareRunIds,
  onSelectRun,
  dark,
  onToggleDark,
  liveEnabled,
  liveStatus,
  liveRunDetected,
  lastUpdateAt,
  updateCount,
  isFetching,
  onToggleLive,
  onRefreshNow,
  children,
}: AppShellProps) {
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    const saved = localStorage.getItem("venus-insight-sidebar");
    return saved ? saved === "open" : true;
  });
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const [switcherQuery, setSwitcherQuery] = useState("");
  const [cmdOpen, setCmdOpen] = useState(false);
  const [configOpen, setConfigOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState("");
  const [cmdIndex, setCmdIndex] = useState(0);
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (!lastUpdateAt) return;
    const t = setInterval(() => setNowMs(Date.now()), 2000);
    return () => clearInterval(t);
  }, [lastUpdateAt]);

  const switcherRef = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    localStorage.setItem("venus-insight-sidebar", sidebarOpen ? "open" : "collapsed");
  }, [sidebarOpen]);

  // Close run switcher on outside click
  useEffect(() => {
    if (!switcherOpen) return;
    const onDown = (e: MouseEvent) => {
      if (switcherRef.current && !switcherRef.current.contains(e.target as Node)) {
        setSwitcherOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [switcherOpen]);

  const activeRun = useMemo(() => runs.find((r) => r.run_id === activeRunId) || runs[0], [runs, activeRunId]);
  const activeRunIdx = useMemo(() => Math.max(0, runs.findIndex((r) => r.run_id === activeRun?.run_id)), [runs, activeRun]);

  const currentNav = useMemo(() => {
    return NAV_ITEMS.find((n) => (n.exact ? location.pathname === n.to : location.pathname.startsWith(n.to))) || NAV_ITEMS[0];
  }, [location.pathname]);

  const switcherRuns = useMemo(() => {
    const q = switcherQuery.trim().toLowerCase();
    return runs.filter(
      (r) =>
        !q ||
        r.run_id.toLowerCase().includes(q) ||
        r.display_name.toLowerCase().includes(q) ||
        r.framework.toLowerCase().includes(q) ||
        r.model.toLowerCase().includes(q)
    );
  }, [runs, switcherQuery]);

  const cmdItems = useMemo<CmdItem[]>(() => {
    const q = cmdQuery.trim().toLowerCase();
    const list: CmdItem[] = [];
    for (const n of NAV_ITEMS) {
      if (!q || n.label.toLowerCase().includes(q)) {
        list.push({
          id: `nav-${n.to}`,
          group: "Views",
          label: n.label,
          meta: `Shortcut ${n.keyHint}`,
          run: () => navigate(n.to),
        });
      }
    }
    runs.forEach((r, i) => {
      if (
        !q ||
        r.run_id.toLowerCase().includes(q) ||
        r.display_name.toLowerCase().includes(q) ||
        r.framework.toLowerCase().includes(q) ||
        r.model.toLowerCase().includes(q)
      ) {
        list.push({
          id: `run-${r.run_id}`,
          group: "Switch Run",
          label: r.display_name,
          meta: `${r.framework} · ${r.gpu_count} GPU · step ${r.max_step}`,
          dotColor: colorForRun(r, i),
          run: () => onSelectRun(r.run_id),
        });
      }
    });
    if (!q || "theme dark light".includes(q)) {
      list.push({
        id: "act-theme",
        group: "Actions",
        label: `Switch to ${dark ? "Light" : "Dark"} Theme`,
        run: onToggleDark,
      });
    }
    if (!q || "sidebar toggle collapse".includes(q)) {
      list.push({
        id: "act-sidebar",
        group: "Actions",
        label: sidebarOpen ? "Collapse Sidebar" : "Expand Sidebar",
        meta: "[",
        run: () => setSidebarOpen((v) => !v),
      });
    }
    if (!q || "live auto refresh pause stream".includes(q)) {
      list.push({
        id: "act-live",
        group: "Actions",
        label: liveEnabled ? "Pause Live Auto-Refresh" : "Resume Live Auto-Refresh",
        run: onToggleLive,
      });
    }
    if (!q || "refresh reload sync".includes(q)) {
      list.push({
        id: "act-refresh",
        group: "Actions",
        label: "Refresh Data Now",
        run: onRefreshNow,
      });
    }
    return list;
  }, [cmdQuery, runs, dark, sidebarOpen, liveEnabled, navigate, onSelectRun, onToggleDark, onToggleLive, onRefreshNow]);

  useEffect(() => {
    setCmdIndex(0);
  }, [cmdQuery, cmdOpen]);

  // Global keyboard shortcuts (⌘K, 1-5 view jump, [ sidebar toggle)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((v) => !v);
        setCmdQuery("");
        return;
      }
      if (cmdOpen) {
        if (e.key === "Escape") {
          setCmdOpen(false);
        } else if (e.key === "ArrowDown") {
          e.preventDefault();
          setCmdIndex((i) => (cmdItems.length ? (i + 1) % cmdItems.length : 0));
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          setCmdIndex((i) => (cmdItems.length ? (i - 1 + cmdItems.length) % cmdItems.length : 0));
        } else if (e.key === "Enter" && cmdItems[cmdIndex]) {
          e.preventDefault();
          cmdItems[cmdIndex].run();
          setCmdOpen(false);
        }
        return;
      }
      if (e.key === "Escape" && switcherOpen) {
        setSwitcherOpen(false);
        return;
      }
      if (isTypingTarget(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "[") {
        setSidebarOpen((v) => !v);
      } else if (e.key >= "1" && e.key <= "5") {
        const target = NAV_ITEMS[Number(e.key) - 1];
        if (target) navigate(target.to);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cmdOpen, cmdItems, cmdIndex, switcherOpen, navigate]);

  const isTimeline = location.pathname.startsWith("/timeline");

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Collapsible Precision Sidebar */}
      <aside
        className={`flex shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-rail)] transition-[width] duration-150 select-none ${
          sidebarOpen ? "w-[200px]" : "w-[54px]"
        }`}
      >
        <div className={`flex h-[46px] items-center border-b border-[var(--border-subtle)] ${sidebarOpen ? "justify-between px-3" : "justify-center"}`}>
          <button
            type="button"
            onClick={() => navigate("/")}
            className="flex items-center gap-2 cursor-pointer"
            title="Venus Insight"
          >
            <VenusMark dark={dark} className="h-[24px] w-[24px] shrink-0" />
            {sidebarOpen && (
              <span className="text-[13px] tracking-tight leading-none">
                <span className="font-semibold text-[var(--ink-primary)]">Venus</span>{" "}
                <span className="font-normal text-[var(--ink-secondary)]">Insight</span>
              </span>
            )}
          </button>
          {sidebarOpen && (
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              title="Collapse sidebar ([)"
              className="btn-ghost btn-icon-sm"
            >
              <PanelLeftClose className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <nav className={`flex flex-1 flex-col gap-1 p-2 ${sidebarOpen ? "" : "items-center"}`}>
          {NAV_ITEMS.map(({ to, label, icon: Icon, exact, keyHint }) => (
            <NavLink
              key={to}
              to={to}
              end={exact}
              title={sidebarOpen ? undefined : `${label} (${keyHint})`}
              className={({ isActive }) =>
                `group relative flex items-center rounded-[4px] transition-colors ${
                  sidebarOpen ? "h-8 w-full justify-between px-2.5" : "h-8 w-8 justify-center"
                } ${
                  isActive
                    ? "bg-[var(--bg-active)] text-[var(--ink-primary)] font-medium"
                    : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-[var(--ink-primary)]" />
                  )}
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Icon className="h-[15px] w-[15px] shrink-0" strokeWidth={1.8} />
                    {sidebarOpen && <span className="text-[13px] truncate">{label}</span>}
                  </span>
                  {sidebarOpen && (
                    <span className="mono text-[10px] text-[var(--ink-muted)] opacity-60 group-hover:opacity-100">
                      {keyHint}
                    </span>
                  )}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <div className={`flex flex-col gap-1 border-t border-[var(--border-subtle)] p-2 ${sidebarOpen ? "" : "items-center"}`}>
          {!sidebarOpen && (
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              title="Expand sidebar ([)"
              className="flex h-8 w-8 items-center justify-center rounded-[4px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}
          <button
            type="button"
            onClick={onToggleDark}
            title={dark ? "Switch to light mode" : "Switch to dark mode"}
            className={`flex items-center rounded-[4px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] cursor-pointer ${
              sidebarOpen ? "h-8 w-full gap-2.5 px-2.5 text-[12px]" : "h-8 w-8 justify-center"
            }`}
          >
            {dark ? <Sun className="h-4 w-4 shrink-0" strokeWidth={1.75} /> : <Moon className="h-4 w-4 shrink-0" strokeWidth={1.75} />}
            {sidebarOpen && <span>{dark ? "Light Mode" : "Dark Mode"}</span>}
          </button>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Top 46px Context Bar */}
        <header className="flex h-[46px] shrink-0 items-center justify-between gap-4 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-5">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="text-[13px] font-semibold tracking-tight text-[var(--ink-primary)] shrink-0">
              {currentNav.label}
            </span>
            <span className="text-[var(--border-strong)]">/</span>

            {/* Custom Precision Run Switcher */}
            {runs.length > 0 && activeRun ? (
              <div className="relative" ref={switcherRef}>
                <button
                  type="button"
                  aria-label="Active run"
                  aria-expanded={switcherOpen}
                  onClick={() => {
                    setSwitcherOpen((v) => !v);
                    setSwitcherQuery("");
                  }}
                  className="btn-outline max-w-[300px]"
                >
                  <span
                    className="status-dot"
                    style={{ background: activeRun.is_live ? "var(--accent-emerald)" : colorForRun(activeRun, activeRunIdx) }}
                  />
                  <span className="mono truncate font-medium">{activeRun.display_name}</span>
                  <span className="mono rounded-[2px] bg-[var(--bg-rail)] px-1 py-0.5 text-[10px] uppercase text-[var(--ink-muted)]">
                    {activeRun.framework}
                  </span>
                  <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)] shrink-0" />
                </button>

                {switcherOpen && (
                  <div className="absolute left-0 top-[34px] z-40 w-[340px] overflow-hidden rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-2xl">
                    <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-2.5 py-2">
                      <Search className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                      <input
                        autoFocus
                        value={switcherQuery}
                        onChange={(e) => setSwitcherQuery(e.target.value)}
                        placeholder="Filter runs…"
                        className="flex-1 bg-transparent text-[12px] text-[var(--ink-primary)] outline-none placeholder:text-[var(--ink-muted)]"
                      />
                    </div>
                    <div className="max-h-[300px] overflow-y-auto p-1.5">
                      {switcherRuns.map((r, i) => {
                        const selected = r.run_id === activeRun.run_id;
                        return (
                          <button
                            key={r.run_id}
                            type="button"
                            onClick={() => {
                              onSelectRun(r.run_id);
                              setSwitcherOpen(false);
                            }}
                            className={`flex w-full items-center justify-between gap-2 rounded-[4px] px-2.5 py-2 text-left text-[12px] cursor-pointer ${
                              selected ? "bg-[var(--bg-active)]" : "hover:bg-[var(--bg-hover)]"
                            }`}
                          >
                            <div className="flex items-center gap-2 min-w-0">
                              <span
                                className="status-dot"
                                style={{ background: r.is_live ? "var(--accent-emerald)" : colorForRun(r, i) }}
                              />
                              <div className="min-w-0">
                                <div className="mono truncate font-medium text-[var(--ink-primary)]">{r.display_name}</div>
                                <div className="mono text-[11px] text-[var(--ink-muted)] truncate">
                                  {r.framework} · {r.gpu_count} GPU · step {r.max_step}
                                </div>
                              </div>
                            </div>
                            {selected && <Check className="h-3.5 w-3.5 text-[var(--ink-primary)] shrink-0" />}
                          </button>
                        );
                      })}
                      {switcherRuns.length === 0 && (
                        <div className="py-4 text-center text-[12px] text-[var(--ink-muted)]">No matching runs</div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <span className="text-[12px] text-[var(--ink-muted)]">No runs discovered</span>
            )}

            {activeRun && (
              <div className="hidden xl:flex items-center gap-2 text-[11px] text-[var(--ink-muted)] ml-1">
                {activeRun.model && <span className="truncate max-w-[200px]">{activeRun.model}</span>}
                <span className="text-[var(--border-strong)]">·</span>
                <span className="mono">{activeRun.gpu_count} GPU</span>
                <span className="text-[var(--border-strong)]">·</span>
                <span className="mono">step {activeRun.max_step}</span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {compareRunIds.length > 1 && (
              <button
                type="button"
                onClick={() => navigate("/metrics")}
                className="btn-outline mono"
              >
                <Activity className="h-3 w-3" />
                {compareRunIds.length} compared
              </button>
            )}

            {activeRun && (
              <button
                type="button"
                onClick={() => setConfigOpen(true)}
                title="View full training launch parameters & environment"
                className="btn-outline text-[12px]"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                <span className="hidden sm:inline">Config</span>
              </button>
            )}

            {/* Live SSE Auto-Refresh Control */}
            {(() => {
              const isActivelyLive = Boolean(activeRun?.is_live || liveRunDetected);
              const ageSec = lastUpdateAt ? Math.max(0, Math.floor((nowMs - lastUpdateAt) / 1000)) : null;
              const ageLabel =
                ageSec === null ? null : ageSec < 5 ? "just now" : ageSec < 60 ? `${ageSec}s ago` : `${Math.floor(ageSec / 60)}m ago`;
              return (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onToggleLive}
                    data-testid="live-toggle"
                    data-live-enabled={String(liveEnabled)}
                    data-live-status={liveStatus}
                    data-live-updates={String(updateCount)}
                    title={
                      !liveEnabled
                        ? "Live auto-refresh paused — click to resume"
                        : isActivelyLive
                          ? "Receiving live updates via SSE — click to pause"
                          : "Connected via SSE (auto-updates when run writes new data) — click to pause"
                    }
                    className="btn-outline"
                  >
                    <span
                      className={`inline-block h-1.5 w-1.5 rounded-full shrink-0 ${
                        !liveEnabled
                          ? "bg-[var(--ink-muted)]"
                          : isActivelyLive
                            ? "bg-[var(--accent-emerald)] animate-pulse"
                            : liveStatus === "reconnecting"
                              ? "bg-[var(--accent-amber)]"
                              : "bg-[var(--accent-sky)]"
                      }`}
                    />
                    <span className="font-medium">
                      {!liveEnabled ? "Paused" : isActivelyLive ? "Live" : "Auto"}
                    </span>
                    {liveEnabled && ageLabel && (
                      <span className="mono text-[10px] text-[var(--ink-muted)] hidden md:inline">
                        · {ageLabel}
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={onRefreshNow}
                    title="Refresh data now"
                    aria-label="Refresh data now"
                    className="btn-outline btn-icon text-[var(--ink-secondary)]"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? "animate-spin" : ""}`} />
                  </button>
                </div>
              );
            })()}

            <button
              type="button"
              onClick={() => {
                setCmdOpen(true);
                setCmdQuery("");
              }}
              className="btn-outline text-[var(--ink-secondary)]"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Search…</span>
              <kbd className="kbd-chip ml-1">⌘K</kbd>
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className={`flex-1 min-h-0 ${isTimeline ? "overflow-hidden" : "overflow-y-auto"}`}>
          {children}
        </main>
      </div>

      {/* Full Keyboard-Driven ⌘K Command Palette */}
      {cmdOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/55 backdrop-blur-[2px] pt-[12vh]"
          onClick={() => setCmdOpen(false)}
        >
          <div
            role="dialog" aria-modal="true" aria-label="Command palette" className="w-full max-w-[540px] overflow-hidden rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
              <Command className="h-4 w-4 text-[var(--ink-muted)]" />
              <input
                autoFocus
                value={cmdQuery}
                onChange={(e) => setCmdQuery(e.target.value)}
                placeholder="Switch run, jump to view, or run action…"
                className="flex-1 bg-transparent text-[13px] text-[var(--ink-primary)] outline-none placeholder:text-[var(--ink-muted)]"
              />
              <button type="button" onClick={() => setCmdOpen(false)} aria-label="Close command palette" className="btn-ghost btn-icon-sm">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="max-h-[380px] overflow-y-auto p-2">
              {cmdItems.length === 0 ? (
                <div className="py-8 text-center text-[12px] text-[var(--ink-muted)]">No matching commands</div>
              ) : (
                cmdItems.map((item, idx) => {
                  const prevGroup = idx > 0 ? cmdItems[idx - 1].group : null;
                  const active = idx === cmdIndex;
                  return (
                    <div key={item.id}>
                      {item.group !== prevGroup && (
                        <div className="px-2.5 pt-2 pb-1 text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                          {item.group}
                        </div>
                      )}
                      <button
                        type="button"
                        ref={(el) => { if (active && el) el.scrollIntoView({ block: "nearest" }); }}
                        onMouseEnter={() => setCmdIndex(idx)}
                        onClick={() => {
                          item.run();
                          setCmdOpen(false);
                        }}
                        className={`flex h-8 w-full items-center justify-between gap-3 rounded-[4px] px-2.5 text-left text-[12px] cursor-pointer ${
                          active ? "bg-[var(--bg-active)] text-[var(--ink-primary)]" : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          {item.dotColor && <span className="status-dot" style={{ background: item.dotColor }} />}
                          <span className="truncate font-medium">{item.label}</span>
                        </span>
                        {item.meta && <span className="mono text-[11px] text-[var(--ink-muted)] shrink-0">{item.meta}</span>}
                      </button>
                    </div>
                  );
                })
              )}
            </div>

            <div className="flex items-center justify-between border-t border-[var(--border-subtle)] bg-[var(--bg-rail)] px-3.5 py-2 text-[11px] text-[var(--ink-muted)]">
              <span className="flex items-center gap-2">
                <kbd className="kbd-chip">↑↓</kbd> navigate
                <kbd className="kbd-chip">↵</kbd> select
                <kbd className="kbd-chip">esc</kbd> close
              </span>
              <span className="mono">Keys 1–5 switch views</span>
            </div>
          </div>
        </div>
      )}
      {activeRun && (
        <LaunchConfigModal
          runId={activeRun.run_id}
          open={configOpen}
          onClose={() => setConfigOpen(false)}
        />
      )}
    </div>
  );
}
