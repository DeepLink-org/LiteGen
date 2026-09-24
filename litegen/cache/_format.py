"""Private persistence identifiers and tensor storage layout.

Version 3 readers accept both WAM and LiteGen brands; writes use LiteGen.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .codec import INT8_SYMMETRIC_CODEC, QUANTIZED_DTYPES

if TYPE_CHECKING:
    from .contracts import ArtifactContract

FORMAT_VERSION = 3
CATALOG_TYPE = "litegen_artifact_cache"
ARTIFACT_TYPE = "litegen_artifact"
LEGACY_CATALOG_TYPES = ("wam_artifact_cache",)
LEGACY_ARTIFACT_TYPES = ("wam_artifact",)
SUPPORTED_CATALOG_TYPES = frozenset({CATALOG_TYPE, *LEGACY_CATALOG_TYPES})
SUPPORTED_ARTIFACT_TYPES = frozenset({ARTIFACT_TYPE, *LEGACY_ARTIFACT_TYPES})
TENSOR_SHARD_BACKEND = f"tensor_shard_v{FORMAT_VERSION}"
OFFSETS_SUFFIX = ".__offsets"
SCALE_SUFFIX = ".__scale"


def uses_int8(contract: ArtifactContract, name: str) -> bool:
    return contract.value_codec == INT8_SYMMETRIC_CODEC and contract.values[name].dtype in QUANTIZED_DTYPES


def storage_names(contract: ArtifactContract) -> set[str]:
    names: set[str] = set()
    for name, spec in contract.values.items():
        names.add(name)
        if spec.ragged:
            names.add(f"{name}{OFFSETS_SUFFIX}")
        if uses_int8(contract, name):
            names.add(f"{name}{SCALE_SUFFIX}")
    return names
