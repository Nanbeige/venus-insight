"""Capture training launch parameters, CLI command, env, and git state.

Pure stdlib: safe to import inside any training/inference worker.
Sensitive environment variables and credential-like launch arguments are redacted
by default; set ``VENUS_INSIGHT_CAPTURE_RAW_ENV=1`` to opt into raw capture.
"""

from __future__ import annotations

import dataclasses
import enum
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

REDACTED_VALUE = "[REDACTED]"

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_|-)(?:"
    r"api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|signing[_-]?key|encryption[_-]?key|ssh[_-]?key|"
    r"(?:api|auth|access|refresh|bearer|session|hf|huggingface|gh|github|gitlab|npm|pypi|docker|bot|oauth|csrf|jwt|pat|sandbox|cloud|service|client|user)[_-]?token|"
    r"secret|password|passwd|pwd|authorization|cookie|credentials?|passphrase"
    r")(?:$|_|-)"
    r"|^token$",
    re.IGNORECASE,
)
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s:]+:[^/@\s]+)@")
_RAW_ENV_FLAGS = {"1", "true", "yes", "on"}


def _should_capture_raw(env: dict[str, str] | None = None) -> bool:
    src = env if env is not None else os.environ
    val = str(
        src.get("VENUS_INSIGHT_CAPTURE_RAW_ENV")
        or os.environ.get("VENUS_INSIGHT_CAPTURE_RAW_ENV")
        or ""
    ).strip().lower()
    return val in _RAW_ENV_FLAGS


def _is_sensitive_key(key: str) -> bool:
    return bool(_SENSITIVE_KEY_RE.search(key))


def _redact_string(value: str) -> str:
    return _URL_USERINFO_RE.sub(rf"\1{REDACTED_VALUE}@", value)


def _redact_mapping(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _is_sensitive_key(ks) and v not in (None, "", False):
                out[ks] = REDACTED_VALUE
            else:
                out[ks] = _redact_mapping(v)
        return out
    if isinstance(obj, list):
        return [_redact_mapping(x) for x in obj]
    if isinstance(obj, str):
        return _redact_string(obj)
    return obj


def _redact_argv(argv: list[str]) -> list[str]:
    out: list[str] = []
    redact_next = False
    for tok in argv:
        s = str(tok)
        if redact_next:
            out.append(REDACTED_VALUE)
            redact_next = False
            continue
        if s.startswith("--") and "=" in s:
            flag, val = s.split("=", 1)
            key = flag.lstrip("-").replace("-", "_")
            out.append(f"{flag}={REDACTED_VALUE}" if (_is_sensitive_key(key) and val) else _redact_string(s))
        elif s.startswith("--"):
            key = s.lstrip("-").replace("-", "_")
            out.append(s)
            if _is_sensitive_key(key):
                redact_next = True
        else:
            out.append(_redact_string(s))
    return out


def _to_json_safe(obj: Any, *, _depth: int = 0) -> Any:
    if _depth > 8:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    # Support OmegaConf DictConfig / ListConfig via duck typing (zero external import)
    if hasattr(obj, "items") and callable(getattr(obj, "items")):
        out: dict[str, Any] = {}
        try:
            items = list(obj.items())
        except (TypeError, AttributeError, ValueError):
            return str(obj)
        for k, v in items:
            out[str(k)] = _to_json_safe(v, _depth=_depth + 1)
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(dataclasses.asdict(obj), _depth=_depth + 1)
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(x, _depth=_depth + 1) for x in obj]
    # Namespace / plain object with __dict__
    if hasattr(obj, "__dict__"):
        try:
            d = vars(obj)
            if isinstance(d, dict):
                return _to_json_safe(d, _depth=_depth + 1)
        except (TypeError, ValueError):
            pass
    return str(obj)


def _extract_args_dict(args_or_config: Any) -> dict[str, Any]:
    if args_or_config is None:
        return {}
    # Try OmegaConf.to_container if passed an OmegaConf object
    if type(args_or_config).__module__.startswith("omegaconf"):
        try:
            import importlib

            oc = importlib.import_module("omegaconf")
            raw = oc.OmegaConf.to_container(args_or_config, resolve=True)
            res = _to_json_safe(raw)
            return res if isinstance(res, dict) else {"value": res}
        except (ImportError, TypeError, ValueError, AttributeError):
            pass
    res = _to_json_safe(args_or_config)
    return res if isinstance(res, dict) else {"value": res}


def _capture_env(env: dict[str, str] | None = None, *, redact_secrets: bool = True) -> dict[str, str]:
    src = env if env is not None else dict(os.environ)
    out: dict[str, str] = {}
    for k in sorted(src.keys(), key=str):
        ks = str(k)
        vs = str(src[k])
        if redact_secrets and _is_sensitive_key(ks) and vs:
            out[ks] = REDACTED_VALUE
        elif redact_secrets:
            out[ks] = _redact_string(vs)
        else:
            out[ks] = vs
    return out


def _capture_git_info(cwd: str) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            text=True,
        ).strip()
        if commit:
            info["commit"] = commit
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            text=True,
        ).strip()
        if branch:
            info["branch"] = branch
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            text=True,
        )
        info["dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def capture_launch_snapshot(
    args_or_config: Any,
    *,
    framework: str = "custom",
    argv: list[str] | None = None,
    env: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
    redact_secrets: bool | None = None,
) -> dict[str, Any]:
    """Capture training launch configuration, CLI command, env, and runtime context."""
    do_redact = (not _should_capture_raw(env)) if redact_secrets is None else bool(redact_secrets)
    raw_cmd = list(sys.argv) if argv is None else list(argv)
    cmd = _redact_argv(raw_cmd) if do_redact else raw_cmd
    try:
        cmd_str = shlex.join(cmd)
    except (TypeError, ValueError):
        cmd_str = " ".join(str(x) for x in cmd)
    cwd = os.getcwd()
    launch_args = _extract_args_dict(args_or_config)
    if do_redact:
        launch_args = _redact_mapping(launch_args)
    snapshot: dict[str, Any] = {
        "framework": framework,
        "launch_args": launch_args,
        "launch_command": cmd,
        "launch_command_str": cmd_str,
        "launch_env": _capture_env(env, redact_secrets=do_redact),
        "runtime": {
            "hostname": socket.gethostname(),
            "cwd": cwd,
            "pid": os.getpid(),
            "python_version": platform.python_version(),
            "git": _capture_git_info(cwd),
        },
    }
    if extra:
        extra_safe = _to_json_safe(extra)
        snapshot["extra"] = _redact_mapping(extra_safe) if do_redact else extra_safe
    return snapshot
