"""Task-local CPU row cache populated by online frozen producers.

The store is a byte-bounded LRU over encoded CPU tensor rows, keyed by
``(artifact_id, key)``.  It knows nothing about which artifacts exist or how
rows are produced: the host application supplies artifact ids, keys, and
already-encoded values.  Row padding/collation helpers live here too so the
stored rows can be re-batched for model consumption.
"""

from __future__ import annotations

import logging
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from .codec import (
    INT8_SYMMETRIC_CODEC,
    CacheRow,
    CacheValue,
    EncodedTensor,
    normalize_value_codec,
    quantize_symmetric_int8,
)

logger = logging.getLogger(__name__)

StoreKey = tuple[str, str]
CacheHitStats = dict[str, dict[str, int]]


def _default_artifact_label(artifact_id: str) -> str:
    return str(artifact_id).replace(".", "_")


def _normalized_hit_counts(values: Mapping[str, Any]) -> dict[str, int]:
    return {
        "hits": int(values.get("hits", 0)),
        "misses": int(values.get("misses", 0)),
    }


def _format_rate(hits: int, misses: int) -> str:
    requests = int(hits) + int(misses)
    return "N/A" if requests == 0 else f"{100.0 * int(hits) / requests:.2f}%"


def format_hit_stats(
    cumulative: Mapping[str, Mapping[str, Any]],
    *,
    window: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Format compact, parseable local-cache hit statistics for training logs."""

    labels = tuple(cumulative)

    def append_scope(
        parts: list[str],
        scope: str,
        values: Mapping[str, Mapping[str, Any]],
    ) -> None:
        normalized = {label: _normalized_hit_counts(values.get(label, {})) for label in labels}
        total_hits = sum(item["hits"] for item in normalized.values())
        total_misses = sum(item["misses"] for item in normalized.values())
        prefix = f"{scope}_" if scope else ""
        parts.extend(
            (
                f"{prefix}hit_rate={_format_rate(total_hits, total_misses)}",
                f"{prefix}hits={total_hits}",
                f"{prefix}misses={total_misses}",
            )
        )
        for label, counts in normalized.items():
            parts.append(f"{label}_{prefix}hit_rate={_format_rate(counts['hits'], counts['misses'])}")

    parts: list[str] = []
    if window is not None:
        append_scope(parts, "window", window)
        append_scope(parts, "cumulative", cumulative)
    else:
        append_scope(parts, "", cumulative)
    return " ".join(parts)


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _value_bytes(value: CacheValue) -> int:
    if isinstance(value, EncodedTensor):
        return _tensor_bytes(value.quantized) + _tensor_bytes(value.scale)
    return _tensor_bytes(value)


def _row_bytes(row: Mapping[str, CacheValue]) -> int:
    return sum(_value_bytes(value) for value in row.values())


def _cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu").contiguous()


def _encode_cpu_value(value: CacheValue, value_codec: str) -> CacheValue:
    if isinstance(value, EncodedTensor):
        return EncodedTensor(
            _cpu_tensor(value.quantized),
            _cpu_tensor(value.scale).to(dtype=torch.float32),
            value.dtype,
        )
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Cache store values must be tensors, got {type(value)}.")
    cpu = _cpu_tensor(value)
    if value_codec == INT8_SYMMETRIC_CODEC and cpu.is_floating_point():
        return quantize_symmetric_int8(cpu)
    return cpu


@dataclass
class TensorRowStore:
    """Byte-bounded LRU of encoded CPU rows for one training rank."""

    max_bytes: int
    label_for_artifact: Any = field(default=_default_artifact_label)
    log_header: str = field(default="[artifact_cache] mode=local")
    _entries: OrderedDict[StoreKey, CacheRow] = field(default_factory=OrderedDict, init=False, repr=False)
    _entry_bytes: dict[StoreKey, int] = field(default_factory=dict, init=False, repr=False)
    _counters: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int)),
        init=False,
        repr=False,
    )
    _resident_bytes: int = field(default=0, init=False, repr=False)
    _peak_bytes: int = field(default=0, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.max_bytes = int(self.max_bytes)
        if self.max_bytes <= 0:
            raise ValueError("TensorRowStore max_bytes must be positive.")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Task-local cache store is closed.")

    def get(self, artifact_id: str, key: str) -> CacheRow | None:
        self._ensure_open()
        store_key = (str(artifact_id), str(key))
        row = self._entries.get(store_key)
        if row is None:
            self._counters[store_key[0]]["misses"] += 1
            return None
        self._entries.move_to_end(store_key)
        self._counters[store_key[0]]["hits"] += 1
        return row

    def put(
        self,
        artifact_id: str,
        key: str,
        values: Mapping[str, CacheValue],
        *,
        value_codec: str,
    ) -> CacheRow:
        """Encode one row on CPU and retain it when it fits the LRU budget."""

        self._ensure_open()
        artifact_id = str(artifact_id)
        store_key = (artifact_id, str(key))
        codec = normalize_value_codec(value_codec)
        if not values:
            raise ValueError("Cache rows must contain at least one value.")
        row = {str(name): _encode_cpu_value(value, codec) for name, value in values.items()}
        size = _row_bytes(row)
        self._counters[artifact_id]["writes"] += 1
        existing = self._entries.pop(store_key, None)
        if existing is not None:
            self._resident_bytes -= self._entry_bytes.pop(store_key)
        if size > self.max_bytes:
            self._counters[artifact_id]["oversize_skips"] += 1
            logger.warning(
                "Task-local cache row exceeds the per-rank budget and will not be "
                "retained: artifact=%s key=%s row_bytes=%d max_bytes=%d",
                artifact_id,
                key,
                size,
                self.max_bytes,
            )
            return row
        self._entries[store_key] = row
        self._entry_bytes[store_key] = size
        self._resident_bytes += size
        while self._resident_bytes > self.max_bytes:
            evicted_key, _ = self._entries.popitem(last=False)
            evicted_bytes = self._entry_bytes.pop(evicted_key)
            self._resident_bytes -= evicted_bytes
            self._counters[evicted_key[0]]["evictions"] += 1
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return row

    def stats(self) -> dict[str, Any]:
        per_artifact: dict[str, dict[str, int]] = {}
        resident_entries: dict[str, int] = defaultdict(int)
        resident_bytes: dict[str, int] = defaultdict(int)
        for store_key in self._entries:
            artifact_id = store_key[0]
            resident_entries[artifact_id] += 1
            resident_bytes[artifact_id] += self._entry_bytes[store_key]
        artifact_ids = set(self._counters) | set(resident_entries)
        for artifact_id in sorted(artifact_ids):
            counters = dict(self._counters[artifact_id])
            counters["resident_entries"] = resident_entries[artifact_id]
            counters["resident_bytes"] = resident_bytes[artifact_id]
            per_artifact[artifact_id] = counters
        return {
            "max_bytes": self.max_bytes,
            "resident_bytes": self._resident_bytes,
            "peak_bytes": self._peak_bytes,
            "resident_entries": len(self._entries),
            "artifacts": per_artifact,
        }

    def hit_stats(self) -> CacheHitStats:
        label = self.label_for_artifact
        stats = self.stats()
        return {
            label(artifact_id): _normalized_hit_counts(counters) for artifact_id, counters in stats["artifacts"].items()
        }

    def close(
        self,
        *,
        log_final: bool = True,
        hit_stats: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            return {
                "max_bytes": self.max_bytes,
                "resident_bytes": 0,
                "peak_bytes": self._peak_bytes,
                "resident_entries": 0,
                "artifacts": {},
            }
        stats = self.stats()
        if log_final:
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 0
            )
            counters = (
                {str(label): _normalized_hit_counts(values) for label, values in hit_stats.items()}
                if hit_stats is not None
                else {
                    self.label_for_artifact(artifact_id): _normalized_hit_counts(values)
                    for artifact_id, values in stats["artifacts"].items()
                }
            )
            evictions = sum(int(values.get("evictions", 0)) for values in stats["artifacts"].values())
            oversize_skips = sum(int(values.get("oversize_skips", 0)) for values in stats["artifacts"].values())
            logger.info(
                "%s scope=local-final rank=%d "
                "%s resident_bytes=%d peak_bytes=%d resident_entries=%d "
                "evictions=%d oversize_skips=%d",
                self.log_header,
                rank,
                format_hit_stats(counters),
                stats["resident_bytes"],
                stats["peak_bytes"],
                stats["resident_entries"],
                evictions,
                oversize_skips,
            )
        self._entries.clear()
        self._entry_bytes.clear()
        self._resident_bytes = 0
        self._closed = True
        return stats
