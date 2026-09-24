"""Sample-key bindings over immutable tensor snapshots."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data._utils.collate import default_collate

from .contracts import ArtifactContract, ValidatedCacheSnapshot
from .errors import CacheError
from .repository import CacheReadSession, CacheRepository
from .settings import CacheSettings


def _sample_key(sample: Mapping[str, Any]) -> str:
    return str(sample["key"])


@dataclass
class CacheBinding:
    snapshot: ValidatedCacheSnapshot | None = None
    contracts: Mapping[str, ArtifactContract] = field(default_factory=dict)
    output_keys: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    settings: CacheSettings = field(default_factory=CacheSettings)
    key_fn: Callable[[Mapping[str, Any]], str] = _sample_key
    partial_artifact_hit_keys: Mapping[str, str] = field(default_factory=dict)
    _session: CacheReadSession | None = field(default=None, init=False, repr=False)
    _session_pid: int | None = field(default=None, init=False, repr=False)

    @property
    def enabled(self) -> bool:
        return self.snapshot is not None

    def _reader(self) -> CacheReadSession:
        if self.snapshot is None:
            raise RuntimeError("Disabled cache binding has no reader.")
        if self._session_pid != os.getpid():
            self.close()
        if self._session is None:
            self._session = CacheRepository(self.snapshot.root, settings=self.settings).open_snapshot(
                self.snapshot, self.contracts
            )
            self._session_pid = os.getpid()
        return self._session

    def enrich_batch(
        self,
        samples: Sequence[Mapping[str, Any]],
        collated: Mapping[str, Any],
    ) -> dict[str, Any]:
        result = dict(collated)
        if not self.enabled:
            return result
        try:
            keys = [self.key_fn(sample) for sample in samples]
        except KeyError as exc:
            raise CacheError(f"Cache key function requires sample field {exc}.") from exc
        if not all(isinstance(key, str) for key in keys):
            raise TypeError("Cache key_fn must return a string.")
        session = self._reader()
        for artifact_id in self.contracts:
            hit_output_key = self.partial_artifact_hit_keys.get(artifact_id)
            if hit_output_key is None:
                bundle = session.get_artifact(artifact_id, keys)
            else:
                bundle, hit_mask = session.get_available_many(artifact_id, keys)
                result[hit_output_key] = torch.tensor(hit_mask, dtype=torch.bool)
                if bundle is None:
                    continue
            mapping = self.output_keys.get(artifact_id)
            if mapping is None or set(mapping) != set(bundle):
                raise CacheError(f"Runtime tensor mapping mismatch for {artifact_id}.")
            result.update({output_key: bundle[name] for name, output_key in mapping.items()})
        return result

    def enrich_item(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        values = self.enrich_batch([sample], {})
        return {**sample, **{name: value[0] for name, value in values.items()}}

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        self._session_pid = None

    def __getstate__(self) -> dict[str, Any]:
        # Workers open their own reader. The PID check also handles fork without pickle.
        return {**self.__dict__, "_session": None, "_session_pid": None}


@dataclass
class CacheCollator:
    binding: CacheBinding
    base_collate: Callable[[Sequence[Any]], Any] = default_collate

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        collated = self.base_collate(samples)
        if not isinstance(collated, Mapping):
            raise TypeError(f"Cache collate base must return a mapping, got {type(collated)}.")
        return self.binding.enrich_batch(samples, collated)
