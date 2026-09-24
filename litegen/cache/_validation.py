"""Shard payload checks and bounded, read-once offline validation."""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from ._format import FORMAT_VERSION, OFFSETS_SUFFIX, SCALE_SUFFIX, storage_names, uses_int8
from ._io import torch_load_cpu
from .contracts import ArtifactContract
from .errors import CacheError
from .settings import CacheSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ShardValidationResult:
    rows: int
    total_bytes: int
    stat_seconds: float
    read_seconds: float
    hash_seconds: float
    load_seconds: float
    check_seconds: float


def validate_shard_payload(
    path: Path,
    payload: Any,
    *,
    contract: ArtifactContract,
    build_id: str,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    if not isinstance(payload, dict):
        raise CacheError(f"Invalid {contract.artifact_id} shard payload: {path}")
    if int(payload.get("schema_version", -1)) != FORMAT_VERSION:
        raise CacheError(f"{contract.artifact_id} shard schema mismatch: {path}")
    if str(payload.get("artifact_id")) != contract.artifact_id:
        raise CacheError(f"{contract.artifact_id} shard artifact mismatch: {path}")
    if str(payload.get("build_id")) != build_id:
        raise CacheError(f"{contract.artifact_id} shard build mismatch: {path}")
    keys = payload.get("keys")
    values = payload.get("values")
    if not isinstance(keys, list) or not isinstance(values, dict):
        raise CacheError(f"Invalid {contract.artifact_id} shard values: {path}")
    if set(values) != storage_names(contract):
        raise CacheError(f"{contract.artifact_id} shard tensor names mismatch: {path}")
    normalized_values: dict[str, torch.Tensor] = {}
    for name, spec in contract.values.items():
        tensor = values[name]
        if not isinstance(tensor, torch.Tensor):
            raise CacheError(f"{contract.artifact_id}.{name} is not a tensor: {path}")
        logical_prefix: tuple[int, ...]
        if spec.ragged:
            offsets_name = f"{name}{OFFSETS_SUFFIX}"
            offsets = values[offsets_name]
            if (
                not isinstance(offsets, torch.Tensor)
                or offsets.dtype != torch.int64
                or tuple(offsets.shape) != (len(keys) + 1,)
                or int(offsets[0]) != 0
                or bool((offsets[1:] < offsets[:-1]).any().item())
                or int(offsets[-1]) != int(tensor.shape[0])
            ):
                raise CacheError(f"{contract.artifact_id}.{name} ragged offsets are invalid: {path}")
            logical_prefix = (int(offsets[-1]), *spec.shape[1:])
            normalized_values[offsets_name] = offsets.contiguous()
        else:
            logical_prefix = (len(keys), *spec.shape)
        expected_dtype = torch.int8 if uses_int8(contract, name) else spec.dtype
        if tuple(tensor.shape) != logical_prefix:
            raise CacheError(f"{contract.artifact_id}.{name} shard shape mismatch: {path}")
        if tensor.dtype != expected_dtype:
            raise CacheError(f"{contract.artifact_id}.{name} shard dtype mismatch: {path}")
        normalized_values[name] = tensor.contiguous()
        if uses_int8(contract, name):
            scale_name = f"{name}{SCALE_SUFFIX}"
            scale = values[scale_name]
            expected_scale_shape = (*logical_prefix[:-1], 1)
            if (
                not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or tuple(scale.shape) != expected_scale_shape
            ):
                raise CacheError(f"{contract.artifact_id}.{name} INT8 scale mismatch: {path}")
            normalized_values[scale_name] = scale.contiguous()
    return normalized_values, [str(key) for key in keys]


def _validate_one_shard(
    path: Path,
    metadata: Mapping[str, Any],
    references: Mapping[int, str],
    *,
    contract: ArtifactContract,
    build_id: str,
) -> _ShardValidationResult:
    stat_started = time.perf_counter()
    try:
        file_stat = path.stat()
    except FileNotFoundError as exc:
        raise CacheError(f"Missing {contract.artifact_id} shard: {path}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise CacheError(f"Missing {contract.artifact_id} shard: {path}")
    expected_bytes = int(metadata["bytes"])
    if int(file_stat.st_size) != expected_bytes:
        raise CacheError(f"{contract.artifact_id} shard size mismatch: {path}")
    stat_seconds = time.perf_counter() - stat_started

    read_started = time.perf_counter()
    try:
        serialized = path.read_bytes()
    except FileNotFoundError as exc:
        raise CacheError(f"Missing {contract.artifact_id} shard: {path}") from exc
    read_seconds = time.perf_counter() - read_started
    if len(serialized) != expected_bytes:
        raise CacheError(f"{contract.artifact_id} shard size mismatch: {path}")

    hash_started = time.perf_counter()
    checksum = hashlib.sha256(serialized).hexdigest()
    hash_seconds = time.perf_counter() - hash_started
    if checksum != str(metadata["sha256"]):
        raise CacheError(f"{contract.artifact_id} shard checksum mismatch: {path}")

    load_started = time.perf_counter()
    try:
        payload = torch_load_cpu(serialized)
    except Exception as exc:
        raise CacheError(f"Unable to load {contract.artifact_id} shard {path}: {exc}") from exc
    load_seconds = time.perf_counter() - load_started

    check_started = time.perf_counter()
    values, shard_keys = validate_shard_payload(path, payload, contract=contract, build_id=build_id)
    del values, payload, serialized
    if set(references) != set(range(len(shard_keys))):
        raise CacheError(f"{contract.artifact_id} index does not cover every row: {path}")
    if int(metadata["rows"]) != len(shard_keys):
        raise CacheError(f"{contract.artifact_id} shard row count mismatch: {path}")
    for offset, key in references.items():
        if shard_keys[offset] != key:
            raise CacheError(f"{contract.artifact_id} index/shard key mismatch: {path}")
    check_seconds = time.perf_counter() - check_started
    return _ShardValidationResult(
        rows=len(shard_keys),
        total_bytes=expected_bytes,
        stat_seconds=stat_seconds,
        read_seconds=read_seconds,
        hash_seconds=hash_seconds,
        load_seconds=load_seconds,
        check_seconds=check_seconds,
    )


def validate_shards(
    root: Path,
    *,
    contract: ArtifactContract,
    build_id: str,
    settings: CacheSettings,
    references: Mapping[str, Mapping[int, str]],
    metadata_by_name: Mapping[str, Mapping[str, Any]],
) -> tuple[int, int, dict[str, float], int]:
    shard_names = sorted(references)
    largest_shard = max(int(metadata["bytes"]) for metadata in metadata_by_name.values())
    # During read-once validation each worker can hold both serialized bytes
    # and the deserialized tensor storage at the same time.
    estimated_bytes_per_worker = max(1, largest_shard * 2)
    memory_limited_workers = max(
        1,
        settings.validation_max_inflight_bytes // estimated_bytes_per_worker,
    )
    workers = min(
        settings.validation_workers,
        os.cpu_count() or 1,
        memory_limited_workers,
        len(metadata_by_name),
    )
    phase_started = time.perf_counter()
    last_progress = phase_started
    completed = 0
    validated_rows = 0
    validated_bytes = 0
    total_bytes = sum(int(item["bytes"]) for item in metadata_by_name.values())
    timings = {
        "stat": 0.0,
        "read": 0.0,
        "hash": 0.0,
        "load": 0.0,
        "check": 0.0,
    }

    logger.info(
        "Cache shard validation start: artifact=%s shards=%d bytes=%.2f GiB "
        "workers=%d requested_workers=%d max_inflight=%.2f GiB",
        contract.artifact_id,
        len(shard_names),
        total_bytes / (1024**3),
        workers,
        settings.validation_workers,
        settings.validation_max_inflight_bytes / (1024**3),
    )

    def record(result: _ShardValidationResult) -> None:
        nonlocal completed, validated_rows, validated_bytes, last_progress
        completed += 1
        validated_rows += result.rows
        validated_bytes += result.total_bytes
        timings["stat"] += result.stat_seconds
        timings["read"] += result.read_seconds
        timings["hash"] += result.hash_seconds
        timings["load"] += result.load_seconds
        timings["check"] += result.check_seconds
        now = time.perf_counter()
        if (
            settings.validation_progress_interval_seconds > 0
            and now - last_progress >= settings.validation_progress_interval_seconds
        ):
            wall = max(now - phase_started, 1e-9)
            logger.info(
                "Cache shard validation progress: artifact=%s "
                "shards=%d/%d bytes=%.2f/%.2f GiB wall=%.1fs "
                "throughput=%.2f GiB/s",
                contract.artifact_id,
                completed,
                len(shard_names),
                validated_bytes / (1024**3),
                total_bytes / (1024**3),
                wall,
                validated_bytes / (1024**3) / wall,
            )
            last_progress = now

    if workers == 1:
        for shard_name in shard_names:
            record(
                _validate_one_shard(
                    root / "shards" / shard_name,
                    metadata_by_name[shard_name],
                    references[shard_name],
                    contract=contract,
                    build_id=build_id,
                )
            )
    else:
        executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="litegen-cache-validate",
        )
        pending: dict[Future[_ShardValidationResult], str] = {}
        shard_iterator = iter(shard_names)

        def submit_one() -> bool:
            try:
                shard_name = next(shard_iterator)
            except StopIteration:
                return False
            future = executor.submit(
                _validate_one_shard,
                root / "shards" / shard_name,
                metadata_by_name[shard_name],
                references[shard_name],
                contract=contract,
                build_id=build_id,
            )
            pending[future] = shard_name
            return True

        try:
            for _ in range(workers):
                if not submit_one():
                    break
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    record(future.result())
                    submit_one()
        except Exception:
            for future in pending:
                future.cancel()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    timings["wall"] = time.perf_counter() - phase_started
    return validated_rows, validated_bytes, timings, workers
