"""Prepare a validated cache snapshot once and share it across ranks."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import torch.distributed as dist

from .contracts import ArtifactContract, PreflightReport, ValidatedCacheSnapshot
from .errors import CacheError
from .repository import CacheRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedSnapshot:
    contracts: Mapping[str, ArtifactContract]
    snapshot: ValidatedCacheSnapshot
    report: PreflightReport

    def missing_artifact_ids(self) -> frozenset[str]:
        return frozenset(name for name, report in self.report.artifacts.items() if report.missing_sample_count)


class ArtifactCacheCoordinator:
    def __init__(self, repository: CacheRepository) -> None:
        self.repository = repository

    def prepare(
        self,
        *,
        build_contracts: Callable[[], Mapping[str, ArtifactContract]],
        build_keys: Callable[[], Iterable[str]],
        allow_partial_artifacts: Iterable[str] = (),
        profiler: Any = None,
    ) -> PreparedSnapshot:
        """Run both builders and preflight on rank zero; propagate failures to every rank."""
        distributed = dist.is_available() and dist.is_initialized()
        main = not distributed or dist.get_rank() == 0
        payload: list[Any] = [None]
        local_error: Exception | None = None
        section = profiler.section("cache/preflight") if profiler is not None else nullcontext()
        with section:
            if main:
                try:
                    contracts = dict(build_contracts())
                    snapshot, report = self.repository.preflight(
                        contracts,
                        expected_keys=build_keys(),
                        allow_partial_artifacts=allow_partial_artifacts,
                    )
                    payload[0] = {"result": PreparedSnapshot(contracts, snapshot, report)}
                except Exception as exc:
                    local_error = exc
                    payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
            # Even builder/keyspace failures reach this collective on every rank.
            if distributed:
                dist.broadcast_object_list(payload, src=0)
        result = payload[0]
        if "error" in result:
            if local_error is not None:
                raise local_error
            raise CacheError(f"Cache preparation failed on rank 0: {result['error']}")
        prepared = result["result"]
        if main:
            logger.info(
                "Cache preflight passed: validation=%s artifacts=%s samples=%d shards=%d bytes=%.2f GiB wall=%.3fs",
                prepared.report.validation_mode,
                list(prepared.contracts),
                prepared.report.sample_count,
                prepared.report.shard_count,
                prepared.report.total_bytes / 1024**3,
                prepared.report.wall_seconds,
            )
            for name in prepared.missing_artifact_ids():
                report = prepared.report.artifacts[name]
                logger.warning(
                    "Cache partial coverage: artifact=%s missing=%d examples=%s",
                    name,
                    report.missing_sample_count,
                    report.missing_examples,
                )
        return prepared
