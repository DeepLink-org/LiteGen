"""Shared persistence I/O for cache metadata and tensor bundles."""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, Mapping

import torch

from .errors import CacheError


def atomic_json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(dict(payload), str(temporary))
    os.replace(temporary, path)


def torch_load_cpu(source: Path | bytes) -> Any:
    handle = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    return torch.load(handle, map_location="cpu", weights_only=True)


def read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise CacheError(f"Unable to read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CacheError(f"{label} must be a JSON object: {path}")
    return payload
