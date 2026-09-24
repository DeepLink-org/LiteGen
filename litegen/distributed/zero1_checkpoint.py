"""Filesystem codec for LiteGen ZeRO-1 optimizer checkpoints."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import torch
import torch.distributed as dist


def _state_api():
    # Imported lazily so ``zero1`` can re-export this module's public helpers.
    from .zero1 import (
        ZERO1_CHECKPOINT_FORMAT_VERSION,
        _check_all_ranks,
        gather_zero1_state,
        get_zero1_local_state,
        load_zero1_local_state,
        load_zero1_state,
    )

    return (
        ZERO1_CHECKPOINT_FORMAT_VERSION,
        _check_all_ranks,
        gather_zero1_state,
        get_zero1_local_state,
        load_zero1_local_state,
        load_zero1_state,
    )


def _atomic_save(state, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_zero1_checkpoint(model, optimizer, path, *, state_format="local"):
    """Collectively save local shards or an explicit full export."""
    version, check_all_ranks, gather_state, get_local_state, _, _ = _state_api()
    path = Path(path)
    group = getattr(optimizer, "process_group", None)
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(group) if distributed else 0
    world = dist.get_world_size(group) if distributed else 1
    error = None
    snapshot = None
    try:
        if state_format not in {"local", "full"}:
            raise ValueError(f"unsupported zero1 checkpoint format: {state_format}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if state_format == "local":
            snapshot = get_local_state(model, optimizer)
    except Exception as exc:
        error = f"snapshot: {exc}"
    check_all_ranks(error, optimizer)

    if state_format == "full":
        snapshot = gather_state(model, optimizer)
        error = None
        try:
            if rank == 0:
                _atomic_save(snapshot, path)
        except Exception as exc:
            error = f"write full export: {exc}"
        check_all_ranks(error, optimizer)
        return

    generation = [uuid.uuid4().hex if rank == 0 else None]
    if distributed:
        src = dist.get_global_rank(group, 0) if group is not None else 0
        dist.broadcast_object_list(generation, src=src, group=group)
    shard_dir = path.with_name(path.name + ".shards")
    error = None
    try:
        shard_dir.mkdir(parents=True, exist_ok=True)
        _atomic_save(
            {"checkpoint_id": generation[0], "optimizer": snapshot},
            shard_dir / f"rank_{rank}.pt",
        )
    except Exception as exc:
        error = f"write local shard: {exc}"
    del snapshot
    check_all_ranks(error, optimizer)

    error = None
    try:
        if rank == 0:
            _atomic_save(
                {
                    "format_version": version,
                    "state_type": "zero1_sharded_manifest",
                    "checkpoint_id": generation[0],
                    "world_size": world,
                    "shard_directory": shard_dir.name,
                },
                path,
            )
    except Exception as exc:
        error = f"write manifest: {exc}"
    check_all_ranks(error, optimizer)


def load_zero1_checkpoint(model, optimizer, path):
    """Load a rank-local shard or full export with CPU file I/O."""
    version, check_all_ranks, _, _, load_local_state, load_state = _state_api()
    path = Path(path)
    group = getattr(optimizer, "process_group", None)
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(group) if distributed else 0
    world = dist.get_world_size(group) if distributed else 1
    state = None
    local = False
    error = None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        local = state.get("state_type") == "zero1_sharded_manifest"
        if local:
            if state.get("format_version") != version or state.get("world_size") != world:
                raise ValueError("manifest version/world_size does not match")
            directory = state["shard_directory"]
            if not isinstance(directory, str) or Path(directory).name != directory or directory in {".", ".."}:
                raise ValueError("invalid shard_directory in manifest")
            shard = torch.load(
                path.parent / directory / f"rank_{rank}.pt",
                map_location="cpu",
                weights_only=True,
            )
            if not state.get("checkpoint_id") or shard.get("checkpoint_id") != state["checkpoint_id"]:
                raise ValueError("incomplete or mixed-generation checkpoint")
            state = shard["optimizer"]
    except Exception as exc:
        error = f"read optimizer checkpoint: {exc}"
    check_all_ranks(error, optimizer)

    # All ranks must choose the same collective loader.
    if distributed:
        modes = [None] * world
        dist.all_gather_object(modes, local, group=group)
        check_all_ranks(
            None if len(set(modes)) == 1 else "inconsistent checkpoint format across ranks",
            optimizer,
        )
    if local:
        load_local_state(model, optimizer, state)
    else:
        load_state(model, optimizer, state)
