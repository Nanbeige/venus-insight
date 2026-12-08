import { apiUrl } from "@/lib/basePath";

export const RUN_PALETTE = [
  "#3b82f6",
  "#10b981",
  "#f59e0b",
  "#ec4899",
  "#8b5cf6",
  "#14b8a6",
  "#ef4444",
  "#0ea5e9",
];

export interface RunKpis {
  reward: number | null;
  reward_metric: string | null;
  kl: number | null;
  kl_metric: string | null;
  response_len: number | null;
  response_len_metric: string | null;
  truncation: number | null;
  truncation_metric: string | null;
}

export interface RunSummary {
  run_id: string;
  display_name: string;
  color: string | null;
  pinned: boolean;
  notes: string;
  tags: string[];
  status: string;
  is_live: boolean;
  live_age_s: number | null;
  framework: string;
  model: string;
  created_at: number | null;
  min_ts: number | null;
  max_ts: number | null;
  duration_s: number;
  total_rows: number;
  max_step: number;
  metric_count: number;
  sample_count: number;
  gpu_count: number;
  has_timeline: boolean;
  streams: Record<string, number>;
  kpis: RunKpis;
  sparkline: number[];
}

export interface MetricFamilyInfo {
  id: string;
  label: string;
  priority: number;
  description: string;
  count: number;
}

export interface MetricCatalogEntry {
  name: string;
  family: string;
  family_label: string;
  step_key: string;
  count: number;
  min_step: number;
  max_step: number;
  latest: number;
  min: number;
  max: number;
}

export interface MetricCatalogResponse {
  run_id: string;
  families: MetricFamilyInfo[];
  metrics: MetricCatalogEntry[];
}

export interface MetricSeriesData {
  step_key: string;
  steps: number[];
  ts: number[];
  values: number[];
  raw: number[];
}

export interface AgentStepItem {
  ts: number;
  step_kind: string;
  tool_name: string;
  status: string;
  sample_id: number | null;
  group_id: number | null;
  trainer_step: number | null;
  turn_index: number;
  t0: number | null;
  t1: number | null;
  duration_ms: number | null;
  queue_ms: number | null;
  arguments: string;
  output: string;
  error: string;
  step_reward: number | null;
  request_id: string | null;
}

export interface ToolHealthItem {
  tool_name: string;
  step_kind: string;
  calls: number;
  errors: number;
  timeouts: number;
  error_rate: number;
  avg_ms: number;
  p95_ms: number;
  avg_queue_ms: number;
}

export interface RolloutItem {
  record_id: string;
  sample_id: number;
  group_id: number | null;
  trainer_step: number | null;
  rollout_id: number | null;
  ts: number | null;
  outcome: string;
  sample_status: string;
  reward: number | null;
  raw_reward: number | null;
  reward_metrics: Record<string, unknown> | null;
  label: string | null;
  environment: string | null;
  eval_name: string | null;
  prompt_tokens: number | null;
  response_tokens: number | null;
  total_tokens: number | null;
  truncated: boolean;
  weight_version: string | null;
  agent_step_count?: number;
  prompt_preview: string;
  response_preview: string;
}

export interface RolloutGroupItem {
  trainer_step: number | null;
  group_id: number;
  size: number;
  mean_reward: number | null;
  std_reward: number;
  min_reward: number | null;
  max_reward: number | null;
  zero_std: boolean;
  avg_response_tokens: number | null;
  max_response_tokens: number | null;
  kept_count: number;
}

export interface RolloutDetail {
  run_id: string;
  sample_id: number;
  terminal: Record<string, unknown> | null;
  segments?: Record<string, unknown>[];
  reward_fact: Record<string, unknown> | null;
  advantage_summary: {
    mean: number;
    std: number;
    min: number | null;
    max: number | null;
    masked_count: number;
  } | null;
  facts: Record<string, unknown>[];
  custom_facts: Record<string, unknown>[];
  siblings: { sample_id: number; reward: number | null; outcome: string; response_tokens: number | null }[];
  agent_steps?: AgentStepItem[];
}

export interface FleetResponse {
  run_id: string;
  topology: { engines: Record<string, unknown>[]; actors: Record<string, unknown>[]; nodes: Record<string, unknown>[] };
  gpus: {
    node: string;
    gpu: number;
    avg_util: number;
    max_util: number;
    avg_mem_mb: number;
    max_mem_mb: number;
    avg_power_w: number;
    last_ts: number | null;
    samples: number;
  }[];
  engines: {
    addr: string;
    worker_type: string;
    backend: string;
    engine_rank: number | null;
    gpus: [string, number][];
    metrics: Record<string, { latest: number | null; mean: number | null; max: number | null; samples: number }>;
  }[];
  events: Record<string, unknown>[];
  tools?: ToolHealthItem[];
}


export interface RunConfigResponse {
  run_id: string;
  framework: string;
  model: string;
  status: string;
  arg_count: number;
  launch_args: Record<string, unknown>;
  launch_command: string[];
  launch_command_str: string;
  launch_env: Record<string, string>;
  runtime: {
    hostname?: string;
    cwd?: string;
    pid?: number;
    python_version?: string;
    git?: { commit?: string; branch?: string; dirty?: boolean };
  };
  metadata: Record<string, unknown>;
}

export interface ParityStepItem {
  step: number;
  rollout_id: number | null;
  ts: number | null;
  n_samples: number;
  n_tokens: number;
  lp_mae: number | null;
  lp_max_abs_diff: number | null;
  lp_kl_approx: number | null;
  is_ratio_mean: number | null;
  is_ratio_p95: number | null;
  is_ratio_max: number | null;
  tis_clip_frac: number | null;
  r3_enabled: boolean;
  r3_mode: string | null;
  r3_expert_layers: number | null;
  r3_topk: number | null;
  r3_token_coverage: number | null;
  r3_replay_match_rate: number | null;
  r3_expert_entropy: number | null;
  status: string;
}

export interface ParitySampleItem {
  trainer_step?: number;
  sample_id: number;
  group_id: number | null;
  n_tokens: number;
  lp_mae: number;
  lp_max_diff: number;
  kl_approx: number;
  is_ratio_mean: number;
  token_diffs?: number[];
}

export interface BufferStepItem {
  step: number;
  rollout_id: number | null;
  ts: number | null;
  stage: string;
  total_generated: number;
  kept: number;
  dropped: number;
  aborted: number;
  keep_rate: number;
  drop_reasons: Record<string, number>;
  queue_pending: number | null;
  queue_ready: number | null;
  buffer_size: number | null;
  staleness_mean: number | null;
  staleness_max: number | null;
}

export interface DiagnosticsResponse {
  run_id: string;
  parity: {
    latest: ParityStepItem | null;
    series: ParityStepItem[];
    worst_samples: ParitySampleItem[];
    count: number;
  };
  buffer: {
    summary: {
      total_generated: number;
      total_kept: number;
      total_dropped: number;
      total_aborted: number;
      overall_keep_rate: number | null;
      latest: BufferStepItem | null;
    };
    drop_reasons: { reason: string; count: number; share: number }[];
    series: BufferStepItem[];
    count: number;
  };
}

export interface LogEntry {
  ts: number;
  sequence: number;
  level: string;
  message: string;
  component: string;
  logger_name: string;
  node: string;
  rank: number | null;
  step: number | null;
  fields: Record<string, unknown>;
}

export interface LogsResponse {
  run_id: string;
  total: number;
  limit: number;
  offset: number;
  order: "asc" | "desc";
  items: LogEntry[];
}

export interface LogFacetsResponse {
  run_id: string;
  total: number;
  levels: Record<string, number>;
  components: Record<string, number>;
  nodes: Record<string, number>;
  ranks: number[];
}

export interface ComputeOutlierItem {
  step: number;
  actual_s: number;
  baseline_s: number;
  excess_s: number;
  modified_z: number;
  direction: "slow" | "fast";
  method: string;
  dominant_stage: string | null;
  stage_deltas: {
    stage: string;
    actual_s: number;
    baseline_s: number;
    delta_s: number;
    contribution_share: number;
  }[];
}

export interface ComputeAnalyticsResponse {
  run_id: string;
  mfu: {
    available: boolean;
    method: string;
    formula: string;
    assumptions: {
      active_params: number | null;
      param_source: string;
      num_gpus: number;
      gpu_peak_tflops: number | null;
      gpu_spec: string;
      flops_per_train_token_coeff: number;
      flops_per_gen_token_coeff: number;
    };
    summary: {
      steps: number;
      mean: number | null;
      p50: number | null;
      p95: number | null;
      min: number | null;
      max: number | null;
      logged_mean: number | null;
    };
    series: {
      step: number;
      e2e_mfu: number | null;
      train_mfu?: number | null;
      rollout_mfu?: number | null;
      logged_mfu?: number | null;
      achieved_tflops_per_gpu?: number | null;
    }[];
  };
  bubbles: {
    available: boolean;
    algorithm: string;
    lane_coverage: { total_lanes: number; analyzed_lanes: number };
    sweep_line: {
      available: boolean;
      wall_time_s: number;
      active_fraction: number;
      idle_bubble_fraction: number;
      stage_shares: Record<string, number>;
      stage_gpu_seconds: Record<string, number>;
    };
    step_decomposition: {
      available: boolean;
      steps: number;
      mean_step_s?: number;
      stage_shares: Record<string, number>;
      unaccounted_bubble_share: number;
    };
    straggler_tail: {
      available: boolean;
      observations: number;
      mean_tail_bubble: number | null;
      p95_tail_bubble: number | null;
      max_tail_bubble: number | null;
      worst_steps: {
        step: number | null;
        stage: string;
        phase_name: string;
        min_s: number;
        mean_s: number;
        max_s: number;
        tail_bubble_fraction: number;
        ranks: number;
      }[];
    };
  };
  outliers: {
    available: boolean;
    algorithm: string;
    source_metric: string;
    window_size?: number;
    z_threshold?: number;
    total_steps: number;
    outlier_count: number;
    outlier_rate: number;
    global_median_s: number | null;
    global_mad_s: number | null;
    outliers: ComputeOutlierItem[];
  };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), { cache: "no-store", ...init });
  if (!res.ok) {
    const txt = await res.text().catch(() => res.statusText);
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listRuns: () => fetchJson<{ runs: RunSummary[] }>("/api/runs").then((r) => r.runs),
  getRun: (runId: string) => fetchJson<RunSummary>(`/api/runs/${encodeURIComponent(runId)}`),
  patchRunMeta: (runId: string, patch: Partial<Pick<RunSummary, "display_name" | "color" | "pinned" | "notes" | "tags">>) =>
    fetchJson(`/api/runs/${encodeURIComponent(runId)}/meta`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  metricCatalog: (runId: string) =>
    fetchJson<MetricCatalogResponse>(`/api/runs/${encodeURIComponent(runId)}/metrics/catalog`),
  metricCatalogMulti: (runIds: string[]) =>
    fetchJson<MetricCatalogResponse>("/api/metrics/catalog", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: runIds }),
    }),
  compareMetrics: (runIds: string[], metrics: string[], smooth = 0, maxPoints = 600) =>
    fetchJson<{ metrics: string[]; runs: Record<string, Record<string, MetricSeriesData>> }>("/api/metrics/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: runIds, metrics, smooth, max_points: maxPoints }),
    }),
  rollouts: (runId: string, params: Record<string, string | number | boolean | undefined>) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== "") q.set(k, String(v));
    }
    return fetchJson<{ run_id: string; total: number; steps: number[]; items: RolloutItem[] }>(
      `/api/runs/${encodeURIComponent(runId)}/rollouts?${q.toString()}`
    );
  },
  rolloutGroups: (runId: string, params: Record<string, string | number | boolean | undefined>) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== "") q.set(k, String(v));
    }
    return fetchJson<{ run_id: string; groups: RolloutGroupItem[] }>(
      `/api/runs/${encodeURIComponent(runId)}/rollouts/groups?${q.toString()}`
    );
  },
  rolloutDetail: (runId: string, sampleId: number) =>
    fetchJson<RolloutDetail>(`/api/runs/${encodeURIComponent(runId)}/rollouts/${sampleId}`),
  fleet: (runId: string) => fetchJson<FleetResponse>(`/api/runs/${encodeURIComponent(runId)}/fleet`),
  runConfig: (runId: string) => fetchJson<RunConfigResponse>(`/api/runs/${encodeURIComponent(runId)}/config`),
  diagnostics: (runId: string) => fetchJson<DiagnosticsResponse>(`/api/runs/${encodeURIComponent(runId)}/diagnostics`),
  compute: (runId: string) => fetchJson<ComputeAnalyticsResponse>(`/api/runs/${encodeURIComponent(runId)}/compute`),
  logs: (runId: string, params: Record<string, string | number | undefined>) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== "") q.set(k, String(v));
    }
    const qs = q.toString();
    return fetchJson<LogsResponse>(`/api/runs/${encodeURIComponent(runId)}/logs${qs ? `?${qs}` : ""}`);
  },
  logFacets: (runId: string) => fetchJson<LogFacetsResponse>(`/api/runs/${encodeURIComponent(runId)}/logs/facets`),
  slimeDebugExportUrl: (runId: string, opts?: { step?: string | number; format?: "pt" | "json" }) => {
    const q = new URLSearchParams();
    if (opts?.step !== undefined && opts.step !== "") q.set("step", String(opts.step));
    if (opts?.format) q.set("format", opts.format);
    const qs = q.toString();
    return apiUrl(`/api/runs/${encodeURIComponent(runId)}/export/slime-debug${qs ? `?${qs}` : ""}`);
  },
};

export function fmtNum(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs === 0) return "0";
  if (abs >= 10000) return `${(val / 1000).toFixed(1)}k`;
  if (abs >= 100) return val.toFixed(1);
  if (abs < 0.001) return val.toExponential(2);
  return Number(val.toPrecision(digits)).toString();
}

export function fmtPct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export function fmtDur(seconds: number | null | undefined): string {
  if (!seconds || !Number.isFinite(seconds) || seconds <= 0) return "—";
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

function _hashRunId(id: string): number {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) {
    h ^= id.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function colorForRun(run: RunSummary, _index = 0): string {
  return run.color || RUN_PALETTE[_hashRunId(run.run_id) % RUN_PALETTE.length];
}
