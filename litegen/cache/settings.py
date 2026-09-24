"""Shared storage and validation settings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

DEFAULT_VALIDATION_WORKERS = 8
DEFAULT_VALIDATION_MAX_INFLIGHT_BYTES = 1024**3
DEFAULT_VALIDATION_PROGRESS_INTERVAL_SECONDS = 30.0


class CacheValidationMode(str, Enum):
    META_ONLY = "meta-only"
    FULL = "full"

    @classmethod
    def parse(cls, value: Any) -> "CacheValidationMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value or cls.META_ONLY.value).strip().lower())
        except ValueError as exc:
            raise ValueError(f"Cache validation_mode must be meta-only or full; got {value!r}.") from exc


@dataclass(frozen=True)
class CacheSettings:
    max_cached_shards: int = 32
    validation_mode: CacheValidationMode = CacheValidationMode.META_ONLY
    validation_workers: int = DEFAULT_VALIDATION_WORKERS
    validation_max_inflight_bytes: int = DEFAULT_VALIDATION_MAX_INFLIGHT_BYTES
    validation_progress_interval_seconds: float = DEFAULT_VALIDATION_PROGRESS_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        object.__setattr__(self, "validation_mode", CacheValidationMode.parse(self.validation_mode))
        for name in ("max_cached_shards", "validation_workers", "validation_max_inflight_bytes"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"Cache {name} must be positive.")
            object.__setattr__(self, name, value)
        interval = float(self.validation_progress_interval_seconds)
        if interval < 0:
            raise ValueError("Cache validation_progress_interval_seconds must be nonnegative.")
        object.__setattr__(self, "validation_progress_interval_seconds", interval)
