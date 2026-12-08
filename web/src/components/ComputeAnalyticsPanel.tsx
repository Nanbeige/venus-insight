import { AlertTriangle, Cpu, Gauge, Layers } from "lucide-react";
import { type ComputeAnalyticsResponse, fmtNum, fmtPct } from "@/lib/api";
import { fmtInt } from "@/lib/format";

const STAGE_COLORS: Record<string, string> = {
  rollout: "#4338ca",
  train: "#0f766e",
  weight_sync: "#be185d",
  reward: "#65a30d",
  ref_logprob: "#0e7490",
  checkpoint: "#0369a1",
  eval: "#b45309",
  other: "var(--ink-muted)",
  bubble: "#b91c1c",
};

const STAGE_LABELS: Record<string, string> = {
  rollout: "Rollout",
  train: "Train",
  weight_sync: "Weight Sync",
  reward: "Reward / RM",
  ref_logprob: "Ref LogProb",
  checkpoint: "Checkpoint",
  eval: "Eval",
  other: "Other",
  bubble: "Idle / Bubble",
};

export function ComputeAnalyticsPanel({ data }: { data: ComputeAnalyticsResponse }) {
  const { mfu, bubbles, outliers } = data;
  if (!mfu.available && !bubbles.available && !outliers.available) {
    return null;
  }

  // Prefer step-level decomposition when perf/* stage timers exist, otherwise exact sweep-line GPU lane union
  const useStepBar = bubbles.step_decomposition.available && Object.keys(bubbles.step_decomposition.stage_shares).length > 0;
  const barSegments: { key: string; share: number }[] = useStepBar
    ? [
        ...Object.entries(bubbles.step_decomposition.stage_shares).map(([k, v]) => ({ key: k, share: v })),
        ...(bubbles.step_decomposition.unaccounted_bubble_share > 0.001
          ? [{ key: "bubble", share: bubbles.step_decomposition.unaccounted_bubble_share }]
          : []),
      ]
    : [
        ...Object.entries(bubbles.sweep_line.stage_shares).map(([k, v]) => ({ key: k, share: v })),
        ...(bubbles.sweep_line.idle_bubble_fraction > 0.001
          ? [{ key: "bubble", share: bubbles.sweep_line.idle_bubble_fraction }]
          : []),
      ];

  return (
    <section className="space-y-3" data-testid="fleet-compute-analytics">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 section-label">
          <Gauge className="h-3.5 w-3.5" />
          <span>Algorithmic Compute Analytics — MFU · Sweep-Line Bubble · MAD Outliers</span>
        </div>
        <span className="mono text-[11px] text-[var(--ink-muted)]">
          {mfu.method === "transformer_flops_formula" ? "Exact Transformer FLOPs" : mfu.method}
        </span>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {/* 1. MFU Card */}
        <div className="surface-panel p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              <Cpu className="h-3.5 w-3.5 text-[var(--accent-blue)]" /> Model FLOPs Utilization (MFU)
            </span>
            <span className="mono text-[11px] text-[var(--ink-muted)]">{fmtInt(mfu.summary.steps)} steps</span>
          </div>
          {mfu.available ? (
            <>
              <div className="flex items-baseline gap-3">
                <span className="mono text-[22px] font-semibold text-[var(--ink-primary)]">
                  {fmtPct(mfu.summary.mean)}
                </span>
                <span className="mono text-[11px] text-[var(--ink-muted)]">
                  p50 {fmtPct(mfu.summary.p50)} · p95 {fmtPct(mfu.summary.p95)}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 border-t border-[var(--border-subtle)] pt-2 text-[11px] text-[var(--ink-muted)]">
                <div>
                  Min / Max:{" "}
                  <span className="mono text-[var(--ink-primary)]">
                    {fmtPct(mfu.summary.min)} / {fmtPct(mfu.summary.max)}
                  </span>
                </div>
                <div>
                  GPUs:{" "}
                  <span className="mono text-[var(--ink-primary)]">{fmtInt(mfu.assumptions.num_gpus)}</span>
                </div>
                {mfu.assumptions.active_params ? (
                  <div className="col-span-2 truncate" title={mfu.assumptions.param_source}>
                    Active Params:{" "}
                    <span className="mono text-[var(--ink-primary)]">
                      {(mfu.assumptions.active_params / 1e9).toFixed(1)}B
                    </span>{" "}
                    <span className="opacity-75">({mfu.assumptions.param_source})</span>
                  </div>
                ) : null}
              </div>
            </>
          ) : (
            <p className="text-[12px] text-[var(--ink-muted)]">
              Requires active model parameter count + throughput or <span className="mono">perf/mfu</span> metric.
            </p>
          )}
        </div>

        {/* 2. Sweep-Line & Barrier Bubble Card */}
        <div className="surface-panel p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              <Layers className="h-3.5 w-3.5 text-[var(--accent-violet)]" /> Bubble &amp; Straggler Tail
            </span>
            <span className="mono text-[11px] text-[var(--ink-muted)]">
              {bubbles.lane_coverage.analyzed_lanes}/{bubbles.lane_coverage.total_lanes} lanes
            </span>
          </div>
          {bubbles.available ? (
            <>
              <div className="flex items-baseline gap-3">
                <span className="mono text-[22px] font-semibold text-[var(--ink-primary)]">
                  {bubbles.step_decomposition.available
                    ? fmtPct(bubbles.step_decomposition.unaccounted_bubble_share)
                    : fmtPct(bubbles.sweep_line.idle_bubble_fraction)}
                </span>
                <span className="text-[11px] text-[var(--ink-muted)]">
                  {bubbles.step_decomposition.available ? "step residual bubble" : "lane idle bubble"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 border-t border-[var(--border-subtle)] pt-2 text-[11px] text-[var(--ink-muted)]">
                <div>
                  GPU Lane Active:{" "}
                  <span className="mono text-[var(--ink-primary)]">
                    {bubbles.sweep_line.available ? fmtPct(bubbles.sweep_line.active_fraction) : "—"}
                  </span>
                </div>
                <div>
                  Barrier Tail (mean/p95):{" "}
                  <span className="mono text-[var(--ink-primary)]">
                    {bubbles.straggler_tail.available
                      ? `${fmtPct(bubbles.straggler_tail.mean_tail_bubble)} / ${fmtPct(bubbles.straggler_tail.p95_tail_bubble)}`
                      : "—"}
                  </span>
                </div>
              </div>
            </>
          ) : (
            <p className="text-[12px] text-[var(--ink-muted)]">No phase spans or step stage timers recorded.</p>
          )}
        </div>

        {/* 3. Statistical Outliers Card */}
        <div className="surface-panel p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
              <AlertTriangle className="h-3.5 w-3.5 text-[var(--accent-amber)]" /> Statistical Step Outliers
            </span>
            <span className="mono text-[11px] text-[var(--ink-muted)]">
              |M| &gt; {outliers.z_threshold ?? 3.5}
            </span>
          </div>
          {outliers.available ? (
            <>
              <div className="flex items-baseline gap-3">
                <span
                  className={`mono text-[22px] font-semibold ${
                    outliers.outlier_count > 0 ? "text-[var(--accent-amber)]" : "text-[var(--accent-emerald)]"
                  }`}
                >
                  {fmtInt(outliers.outlier_count)}
                </span>
                <span className="mono text-[11px] text-[var(--ink-muted)]">
                  / {fmtInt(outliers.total_steps)} steps ({fmtPct(outliers.outlier_rate)})
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 border-t border-[var(--border-subtle)] pt-2 text-[11px] text-[var(--ink-muted)]">
                <div>
                  Median:{" "}
                  <span className="mono text-[var(--ink-primary)]">{fmtNum(outliers.global_median_s, 3)}s</span>
                </div>
                <div>
                  MAD:{" "}
                  <span className="mono text-[var(--ink-primary)]">±{fmtNum(outliers.global_mad_s, 3)}s</span>
                </div>
              </div>
            </>
          ) : (
            <p className="text-[12px] text-[var(--ink-muted)]">Requires ≥ 5 steps for rolling MAD / IQR detection.</p>
          )}
        </div>
      </div>

      {/* Exact Stage & Bubble Breakdown Bar */}
      {barSegments.length > 0 && (
        <div className="surface-panel p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-[var(--ink-primary)]">
              {useStepBar
                ? `Step Wall-Clock Stage Breakdown (${fmtInt(bubbles.step_decomposition.steps)} steps, mean ${fmtNum(bubbles.step_decomposition.mean_step_s, 3)}s)`
                : `Exact O(N log N) Sweep-Line Stage & Idle Bubble Partition (${bubbles.lane_coverage.analyzed_lanes} GPU lanes)`}
            </span>
            <span className="mono text-[var(--ink-muted)]">{bubbles.algorithm}</span>
          </div>
          <div className="flex h-3.5 w-full overflow-hidden rounded bg-[var(--bg-rail)]">
            {barSegments.map((seg) => (
              <div
                key={seg.key}
                style={{
                  width: `${Math.max(0.5, seg.share * 100)}%`,
                  background: STAGE_COLORS[seg.key] || "var(--ink-muted)",
                }}
                title={`${STAGE_LABELS[seg.key] || seg.key}: ${(seg.share * 100).toFixed(2)}%`}
              />
            ))}
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px]">
            {barSegments.map((seg) => (
              <span key={seg.key} className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ background: STAGE_COLORS[seg.key] || "var(--ink-muted)" }}
                />
                <span>{STAGE_LABELS[seg.key] || seg.key}</span>
                <span className="mono font-medium text-[var(--ink-primary)]">{fmtPct(seg.share)}</span>
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Outlier Steps Table (Exact MAD/IQR Z-Score + Linear Stage-Delta Attribution) */}
      {outliers.available && outliers.outliers.length > 0 && (
        <div className="surface-panel overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-2.5 text-[11px]">
            <span className="font-semibold text-[var(--ink-primary)]">
              Detected Outlier Steps (Top {Math.min(10, outliers.outliers.length)} by |Modified Z-Score|)
            </span>
            <span className="mono text-[var(--ink-muted)]">{outliers.algorithm}</span>
          </div>
          <table className="w-full text-left text-[12px]">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                <th className="px-3 py-2">Step</th>
                <th className="px-3 py-2 text-right">Actual</th>
                <th className="px-3 py-2 text-right">Local Median</th>
                <th className="px-3 py-2 text-right">Excess Δ</th>
                <th className="px-3 py-2 text-right">Modified Z</th>
                <th className="px-3 py-2">Linear Stage Attribution (Δstage / Δtotal)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {outliers.outliers.slice(0, 10).map((o) => (
                <tr key={o.step} className="hover:bg-[var(--bg-hover)]/40">
                  <td className="mono px-3 py-2 font-medium text-[var(--ink-primary)]">step {o.step}</td>
                  <td className="mono px-3 py-2 text-right">{fmtNum(o.actual_s, 3)}s</td>
                  <td className="mono px-3 py-2 text-right text-[var(--ink-muted)]">{fmtNum(o.baseline_s, 3)}s</td>
                  <td
                    className={`mono px-3 py-2 text-right font-medium ${
                      o.excess_s > 0 ? "text-[var(--accent-red)]" : "text-[var(--accent-emerald)]"
                    }`}
                  >
                    {o.excess_s > 0 ? "+" : ""}
                    {fmtNum(o.excess_s, 3)}s
                  </td>
                  <td className="mono px-3 py-2 text-right font-semibold text-[var(--accent-amber)]">
                    {o.modified_z > 0 ? "+" : ""}
                    {o.modified_z.toFixed(2)}
                  </td>
                  <td className="px-3 py-2 text-[11px] text-[var(--ink-secondary)]">
                    {o.stage_deltas.length > 0 ? (
                      <div className="flex flex-wrap gap-2">
                        {o.stage_deltas.slice(0, 3).map((sd) => (
                          <span key={sd.stage} className="mono rounded bg-[var(--bg-rail)] px-1.5 py-0.5">
                            {STAGE_LABELS[sd.stage] || sd.stage}: {sd.delta_s >= 0 ? "+" : ""}
                            {fmtNum(sd.delta_s, 2)}s ({Math.round(sd.contribution_share * 100)}%)
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-[var(--ink-muted)]">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
