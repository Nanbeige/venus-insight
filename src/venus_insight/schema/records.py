"""Pure standard-library telemetry record schemas (schema_version=1).

Zero external dependencies: safe to import inside any training/inference worker.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1

STREAMS: tuple[str, ...] = (
    "metrics",
    "phases",
    "trajectories",
    "sample_terminals",
    "sample_train_facts",
    "runtime_events",
    "gpu_util",
    "cpu_util",
    "engine_series",
    "gpu_processes",
    "topology",
    "agent_steps",
    "parity_facts",
    "buffer_events",
    "logs",
)


def _clean_dict(obj: Any) -> dict[str, Any]:
    return asdict(obj)


def compute_prompt_hash(
    prompt: str = "",
    *,
    messages: list[dict[str, Any]] | None = None,
) -> str:
    """Return a deterministic 12-char SHA-1 digest identifying a prompt across runs."""
    if prompt:
        raw = prompt.strip().encode("utf-8", errors="replace")
        return hashlib.sha1(raw).hexdigest()[:12]
    if messages:
        canonical = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha1(canonical.encode("utf-8", errors="replace")).hexdigest()[:12]
    return ""


@dataclass(frozen=True)
class MetricsRecord:
    ts: float
    step_key: str
    step: int
    metrics: dict[str, float]
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class PhaseEvent:
    name: str
    t0: float
    t1: float
    node: str = ""
    gpus: list[int] = field(default_factory=list)
    rank: int | None = None
    role: str = "actor"
    step: int | None = None
    parent: str | None = None
    depth: int | None = None
    schema_version: int = SCHEMA_VERSION

    @property
    def ts(self) -> float:
        return self.t1

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class TrajectoryEvent:
    ts: float
    kind: str  # gen_start, gen_end, reward_start, reward_end, env_step, ...
    sample_index: int | None = None
    group_index: int | None = None
    turn: int = -1
    weight_version: str = ""
    detail: str = ""
    operation_id: str | None = None
    attempt_id: str | None = None
    request_id: str | None = None
    server_identity: str | None = None
    server_url: str | None = None
    time_to_first_token: float | None = None
    e2e_latency: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class SampleTerminalRecord:
    record_id: str
    ts: float
    trainer_step: int | None
    sample_id: int
    group_id: int | None = None
    attempt_id: str = "0"
    rollout_id: int | None = None
    outcome: str = "kept"  # Sample terminal disposition ("kept", "eval", "discarded", or "cancelled")
    sample_status: str = "completed"
    prompt: str = ""
    prompt_hash: str = ""
    response: str = ""
    messages: list[dict[str, Any]] | None = None
    reward: float | None = None
    raw_reward: float | None = None
    reward_metrics: dict[str, Any] | None = None
    label: str | None = None
    environment: str | None = None
    eval_name: str | None = None
    eval_step: int | None = None
    prompt_tokens: int | None = None
    response_tokens: int | None = None
    total_tokens: int | None = None
    truncated: bool = False
    stop_reason: str | None = None
    weight_version: str | None = None
    rollout_log_probs: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.prompt_hash:
            h = compute_prompt_hash(self.prompt, messages=self.messages)
            if h:
                object.__setattr__(self, "prompt_hash", h)

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class RewardFact:
    record_id: str
    ts: float
    sample_id: int
    trainer_step: int | None = None
    rollout_id: int | None = None
    raw_reward: float | None = None
    reward: float | None = None
    producer_stage: str = "rollout"
    extra: dict[str, Any] = field(default_factory=dict)
    fact_type: str = "reward"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class AdvantageFact:
    record_id: str
    ts: float
    sample_id: int
    trainer_step: int | None = None
    rollout_id: int | None = None
    advantage_masked_sum: float | None = None
    advantage_masked_squared_sum: float | None = None
    advantage_masked_count: int | None = None
    advantage_min: float | None = None
    advantage_max: float | None = None
    advantage_values: list[float] | None = None
    advantage_values_truncated: bool = False
    dp_rank: int | None = None
    cp_rank: int | None = None
    cp_size: int | None = None
    producer_stage: str = "actor"
    extra: dict[str, Any] = field(default_factory=dict)
    fact_type: str = "advantage"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class CustomFact:
    """Extensible sample-level training fact for downstream frameworks (e.g. OPD teacher facts)."""

    record_id: str
    ts: float
    fact_type: str
    sample_id: int
    trainer_step: int | None = None
    rollout_id: int | None = None
    producer_stage: str = "custom"
    payload: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        header = {
            "record_id": self.record_id,
            "ts": self.ts,
            "fact_type": self.fact_type,
            "sample_id": self.sample_id,
            "trainer_step": self.trainer_step,
            "rollout_id": self.rollout_id,
            "producer_stage": self.producer_stage,
            "schema_version": self.schema_version,
        }
        return {**self.payload, **header}


@dataclass(frozen=True)
class RuntimeEvent:
    ts: float
    category: str  # infra, engine, trainer, rollout
    event_type: str  # engine_fault, engine_restart, task_controller, ...
    phase: str = "point"  # start, end, point
    step: int | None = None
    node: str = ""
    rank: int | None = None
    gpus: list[int] = field(default_factory=list)
    operation_id: str | None = None
    parent_operation_id: str | None = None
    resource_id: str | None = None
    detail: str = ""
    run_name: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class GpuSample:
    ts: float
    node: str
    gpu: int
    util: float
    mem_mb: float
    power_w: float = 0.0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class CpuSample:
    ts: float
    node: str
    cpu_util_percent: float
    mem_total_bytes: int = 0
    mem_used_bytes: int = 0
    mem_available_bytes: int = 0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class EngineSample:
    ts: float
    addr: str
    metric: str
    value: float
    labels: dict[str, str] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class GpuProcessSample:
    ts: float
    node: str
    gpu: int
    pid: int
    name: str
    mem_mb: float
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(frozen=True)
class TopologySnapshot:
    ts: float
    engines: list[dict[str, Any]] = field(default_factory=list)
    actors: list[dict[str, Any]] = field(default_factory=list)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _clean_dict(self)


@dataclass(slots=True)
class AgentStepRecord:
    """First-class multi-turn agent turn, tool invocation, or sandbox/environment step."""

    ts: float
    step_kind: str = "tool"  # "llm_turn" | "tool" | "sandbox" | "env" | "reward"
    tool_name: str = ""
    status: str = "ok"  # "ok" | "error" | "timeout" | "truncated"
    sample_id: int | None = None
    group_id: int | None = None
    trainer_step: int | None = None
    turn_index: int = 0
    t0: float | None = None
    t1: float | None = None
    duration_ms: float | None = None
    queue_ms: float | None = None
    arguments: str = ""
    output: str = ""
    error: str = ""
    step_reward: float | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_payload(self) -> dict[str, Any]:
        dur = self.duration_ms
        if dur is None and self.t0 is not None and self.t1 is not None:
            dur = max(0.0, (self.t1 - self.t0) * 1000.0)
        return {
            "ts": self.ts,
            "step_kind": self.step_kind,
            "tool_name": self.tool_name,
            "status": self.status,
            "sample_id": self.sample_id,
            "group_id": self.group_id,
            "trainer_step": self.trainer_step,
            "turn_index": self.turn_index,
            "t0": self.t0,
            "t1": self.t1,
            "duration_ms": dur,
            "queue_ms": self.queue_ms,
            "arguments": self.arguments[:4096],
            "output": self.output[:4096],
            "error": self.error[:1024],
            "step_reward": self.step_reward,
            "request_id": self.request_id,
            "extra": self.extra,
            "schema_version": self.schema_version,
        }


@dataclass(slots=True)
class ParityFact:
    """Step-level & sampled per-token rollout-vs-trainer log-prob parity and MoE R3 routing replay telemetry."""

    ts: float
    trainer_step: int
    rollout_id: int | None = None
    n_samples: int = 0
    n_tokens: int = 0
    lp_mae: float | None = None
    lp_max_abs_diff: float | None = None
    lp_kl_approx: float | None = None
    is_ratio_mean: float | None = None
    is_ratio_p95: float | None = None
    is_ratio_max: float | None = None
    tis_clip_frac: float | None = None
    r3_enabled: bool = False
    r3_mode: str | None = None  # "R3" | "R2" | "none"
    r3_expert_layers: int | None = None
    r3_topk: int | None = None
    r3_token_coverage: float | None = None
    r3_replay_match_rate: float | None = None
    r3_expert_entropy: float | None = None
    status: str = "ok"  # "ok" | "warn" | "critical"
    samples: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_payload(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "trainer_step": self.trainer_step,
            "rollout_id": self.rollout_id,
            "n_samples": self.n_samples,
            "n_tokens": self.n_tokens,
            "lp_mae": self.lp_mae,
            "lp_max_abs_diff": self.lp_max_abs_diff,
            "lp_kl_approx": self.lp_kl_approx,
            "is_ratio_mean": self.is_ratio_mean,
            "is_ratio_p95": self.is_ratio_p95,
            "is_ratio_max": self.is_ratio_max,
            "tis_clip_frac": self.tis_clip_frac,
            "r3_enabled": self.r3_enabled,
            "r3_mode": self.r3_mode,
            "r3_expert_layers": self.r3_expert_layers,
            "r3_topk": self.r3_topk,
            "r3_token_coverage": self.r3_token_coverage,
            "r3_replay_match_rate": self.r3_replay_match_rate,
            "r3_expert_entropy": self.r3_expert_entropy,
            "status": self.status,
            "samples": self.samples[:32],
            "extra": self.extra,
            "schema_version": self.schema_version,
        }


@dataclass(slots=True)
class BufferEventRecord:
    """Data buffer / dynamic sampling filter funnel & off-policy staleness telemetry."""

    ts: float
    trainer_step: int
    rollout_id: int | None = None
    stage: str = "rollout_filter"  # "dynamic_sampling" | "rollout_filter" | "replay_buffer" | "train_batch"
    total_generated: int = 0
    kept: int = 0
    dropped: int = 0
    aborted: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    queue_pending: int | None = None
    queue_ready: int | None = None
    buffer_size: int | None = None
    staleness_mean: float | None = None
    staleness_max: int | None = None
    keep_rate: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_payload(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "trainer_step": self.trainer_step,
            "rollout_id": self.rollout_id,
            "stage": self.stage,
            "total_generated": self.total_generated,
            "kept": self.kept,
            "dropped": self.dropped,
            "aborted": self.aborted,
            "drop_reasons": self.drop_reasons,
            "queue_pending": self.queue_pending,
            "queue_ready": self.queue_ready,
            "buffer_size": self.buffer_size,
            "staleness_mean": self.staleness_mean,
            "staleness_max": self.staleness_max,
            "keep_rate": self.keep_rate,
            "extra": self.extra,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class LogRecord:
    """Structured training / inference / system log entry."""

    ts: float
    level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    message: str = ""
    component: str = "trainer"
    logger_name: str = ""
    node: str = ""
    rank: int | None = None
    step: int | None = None
    fields: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_payload(self) -> dict[str, Any]:
        return {
            "ts": float(self.ts),
            "level": str(self.level or "INFO").upper(),
            "message": str(self.message),
            "component": str(self.component or "trainer"),
            "logger_name": str(self.logger_name or ""),
            "node": str(self.node or ""),
            "rank": int(self.rank) if self.rank is not None else None,
            "step": int(self.step) if self.step is not None else None,
            "fields": dict(self.fields) if self.fields else {},
            "schema_version": self.schema_version,
        }
