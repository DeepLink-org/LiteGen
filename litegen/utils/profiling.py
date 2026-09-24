"""Optional runtime profiling helpers for distributed synchronization."""

import os
import time

import torch


def _env_flag(name):
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


def profile_steps_enabled():
    """Read the library's step-timing switch at the operation boundary."""
    return _env_flag("LITEGEN_PROFILE_STEPS")


def trace_sync_enabled():
    """Read the library's synchronization-timing switch without import caching."""
    return _env_flag("LITEGEN_TRACE_SYNC")


_SYNC_PHASES = {}
_SYNC_MARK = [0.0]


def sync_phase_start(_name):
    if not trace_sync_enabled():
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _SYNC_MARK[0] = time.perf_counter()


def sync_phase_end(name):
    if not trace_sync_enabled():
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _SYNC_PHASES[name] = _SYNC_PHASES.get(name, 0.0) + time.perf_counter() - _SYNC_MARK[0]


def sync_phase_count(name, value):
    if trace_sync_enabled():
        _SYNC_PHASES[name] = _SYNC_PHASES.get(name, 0) + value


def sync_phase_report():
    if not trace_sync_enabled():
        return
    parts = " ".join(
        f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
        for key, value in sorted(_SYNC_PHASES.items())
    )
    print(f"[LiteGen Zero1 sync phases] {parts}", flush=True)
    _SYNC_PHASES.clear()
