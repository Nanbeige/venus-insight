import { useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import "@/features/timeline/timeline.css";
import { mountTimeline, type TimelineHandle } from "@/features/timeline/engine";
import type { RunSummary } from "@/lib/api";
import { apiUrl } from "@/lib/basePath";

interface TimelinePageProps {
  runs: RunSummary[];
  activeRunId: string;
  onSelectRun: (runId: string) => void;
  dark: boolean;
}

export function TimelinePage({ runs, activeRunId, onSelectRun, dark }: TimelinePageProps) {
  const navigate = useNavigate();
  const navRef = useRef(navigate);
  navRef.current = navigate;
  const rootRef = useRef<HTMLDivElement>(null);
  const handleRef = useRef<TimelineHandle | null>(null);
  const darkRef = useRef(dark);
  darkRef.current = dark;

  const activeRun = runs.find((r) => r.run_id === activeRunId);
  const hasTimeline = Boolean(activeRun?.has_timeline);

  useEffect(() => {
    if (!activeRunId || !hasTimeline || !rootRef.current) return;
    const mounted = mountTimeline(rootRef.current, {
      runId: activeRunId,
      apiRoot: apiUrl("/api/"),
      dark: darkRef.current,
      navigate: (path: string) => navRef.current(path),
    });
    handleRef.current = mounted;
    return () => {
      mounted.destroy();
      handleRef.current = null;
    };
  }, [activeRunId, hasTimeline]);

  useEffect(() => {
    handleRef.current?.setTheme(dark);
  }, [dark]);

  function dispatchShortcut(key: string) {
    window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
  }

  if (!activeRunId || !activeRun) {
    return (
      <div className="flex h-full items-center justify-center text-[13px] text-[var(--ink-muted)]">
        Select a run to inspect its GPU &amp; engine timeline.
      </div>
    );
  }

  if (!hasTimeline) {
    const withTl = runs.filter((r) => r.has_timeline);
    return (
      <div className="flex h-full flex-col items-center justify-center p-6 text-center space-y-4">
        <div className="space-y-1">
          <div className="text-[15px] font-semibold">No Timeline Telemetry in {activeRun.display_name}</div>
          <p className="text-[12px] text-[var(--ink-muted)]">
            This run recorded scalar metrics and rollouts only (no GPU/phase/request timeline streams).
          </p>
        </div>
        {withTl.length > 0 && (
          <div className="flex flex-wrap items-center justify-center gap-2">
            {withTl.map((r) => (
              <button
                key={r.run_id}
                type="button"
                onClick={() => onSelectRun(r.run_id)}
                className="btn-outline mono"
              >
                Open {r.display_name} ({r.gpu_count} GPU)
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="vtl" ref={rootRef} key={activeRunId}>
      <div id="app">
        <header>
          <span id="run" />
          <span id="live" className="live" />
          <button id="follow" className="btn" type="button" title="Keep the live edge in view (L)">
            Follow live
          </button>
          <button id="mbtn" className="btn" type="button">
            + Metrics <span id="mcount">0</span>
          </button>
          <button className="btn" type="button" onClick={() => dispatchShortcut("f")} title="Fit full run (F)">
            Fit
          </button>
          <button className="btn" type="button" onClick={() => dispatchShortcut("c")} title="Collapse all rows (C)">
            Collapse
          </button>
          <span id="win" />
        </header>
        <div id="sub">
          <span id="an" />
          <span id="sel" />
        </div>
        <main>
          <canvas id="cv" />
          <canvas id="ov" />
          <div id="loading" data-testid="timeline-loading">
            <div className="vtl-loading-card">
              <div className="vtl-loading-head">
                <span className="vtl-spinner" aria-hidden="true" />
                <span id="loading-title">Loading Timeline…</span>
                <span id="loading-elapsed" className="mono">0.0s</span>
              </div>
              <div id="loading-detail" className="vtl-loading-detail">
                Building index &amp; loading manifest for {activeRun.display_name}…
              </div>
              <div className="vtl-loading-bar">
                <div id="loading-progress" className="vtl-loading-bar-fill" style={{ width: "18%" }} />
              </div>
            </div>
          </div>
          <div id="err" />
          <div id="panel" />
        </main>
        <footer>
          <span className="lg"><i className="s3" />train</span>
          <span className="lg"><i className="ramp" style={{ background: "linear-gradient(90deg,rgba(67,56,202,.18),#4338ca)" }} />rollout · in-flight</span>
          <span className="lg"><i className="s4" />weight sync</span>
          <span className="lg"><i className="s5" />offload</span>
          <span className="lg"><i className="s6" />prep</span>
          <span className="lg"><i className="s7" />ckpt</span>
          <span className="lg"><i className="s8" />aux</span>
          <span className="lg"><i className="s11" />concurrent</span>
          <span className="lg"><i className="s9" />error</span>
          <span className="lg"><i className="s1" />idle</span>
          <span className="hint">
            <kbd>W</kbd><kbd>S</kbd> zoom · <kbd>A</kbd><kbd>D</kbd> pan · <kbd>E</kbd> expand · <kbd>F</kbd> fit · <kbd>L</kbd> live · <span id="status" className="mono" />
          </span>
        </footer>
      </div>
      <div id="picker">
        <input id="mq" placeholder="Filter metrics…" autoComplete="off" />
        <div id="mlist" />
      </div>
      <div id="tip" />
    </div>
  );
}
