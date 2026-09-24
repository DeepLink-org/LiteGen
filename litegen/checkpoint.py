"""Canonical model-state loading and exporting for LiteGen."""

from __future__ import annotations

import os
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel

from .distributed.group_initializer import CommMode
from .utils.ema import ShardedEMA

_WRAPPER_KEYS = ("state_dict", "model", "weights")


_SHARDED_OPTIONS = StateDictOptions(full_state_dict=False, cpu_offload=False, strict=True)


class _DCPState:
    def __init__(self, model: nn.Module, optimizer=None, ema=None):
        self.model = model
        self.optimizer = optimizer
        self.ema = ema
        self.fsdp2 = isinstance(model, FSDPModule)
        self.ddp = isinstance(model, DistributedDataParallel)
        if not (self.fsdp2 or self.ddp):
            raise NotImplementedError("DCP model state supports only FSDP2 and DDP models")
        if self.ema is not None and not self.fsdp2:
            raise NotImplementedError("DCP EMA is currently supported only for FSDP2")

    def state_dict(self):
        if self.optimizer is None:
            model_state = get_model_state_dict(self.model, options=_SHARDED_OPTIONS)
            optimizer_state = None
        else:
            model_state, optimizer_state = get_state_dict(self.model, self.optimizer, options=_SHARDED_OPTIONS)
        state = {"model": model_state}
        state["buffers"] = {name: value.detach() for name, value in self.model.named_buffers()}
        if optimizer_state is not None:
            state["optimizer"] = optimizer_state
        if self.ema is not None:
            if not isinstance(self.ema, ShardedEMA):
                raise NotImplementedError("FSDP2 DCP EMA requires ShardedEMA")
            state["ema"] = self.ema._dcp_state_dict()
        return state

    def load_state_dict(self, state):
        if self.optimizer is None:
            set_model_state_dict(self.model, state["model"], options=_SHARDED_OPTIONS)
        else:
            set_state_dict(
                self.model,
                self.optimizer,
                model_state_dict=state["model"],
                optim_state_dict=state["optimizer"],
                options=_SHARDED_OPTIONS,
            )
        for name, target in self.model.named_buffers():
            target.copy_(state["buffers"][name].to(target.device))
        if self.ema is not None:
            if not isinstance(self.ema, ShardedEMA):
                raise NotImplementedError("FSDP2 DCP EMA requires ShardedEMA")
            self.ema._load_dcp_state_dict(state["ema"])


def _save_dcp_model_state(path, model, optimizer=None, ema=None):
    """Save an FSDP2 or DDP model state with PyTorch Distributed Checkpoint."""

    state = _DCPState(model, optimizer=optimizer, ema=ema)
    return dcp.save(
        {"state": state},
        checkpoint_id=path,
    )


def _load_dcp_model_state(path, model, optimizer=None, ema=None):
    """Load an FSDP2 or DDP model state with PyTorch Distributed Checkpoint."""

    state = _DCPState(model, optimizer=optimizer, ema=ema)
    dcp.load(
        {"state": state},
        checkpoint_id=path,
    )


def _unwrap_mapping(raw: object) -> Mapping:
    if not isinstance(raw, Mapping):
        raise TypeError(f"model full state must be a mapping, got {type(raw).__name__}")
    wrapper = next((key for key in _WRAPPER_KEYS if key in raw), None)
    if wrapper is None:
        return raw
    state = raw[wrapper]
    if not isinstance(state, Mapping):
        raise TypeError(f"model full state wrapper {wrapper!r} must contain a mapping")
    if any(key in state for key in _WRAPPER_KEYS):
        raise ValueError("model full state may contain at most one state_dict/model/weights wrapper")
    return state


def load_full_state(path: str | os.PathLike[str]) -> OrderedDict[str, torch.Tensor]:
    """Read one model's canonical, unsharded tensor mapping on the caller's rank."""

    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    raw = _unwrap_mapping(raw)
    if any(not isinstance(key, str) for key in raw):
        raise ValueError("model full state keys must be strings")
    result = OrderedDict()
    for key in sorted(raw):
        value = raw[key]
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise ValueError("model full state must contain tensor values only")
        result[key] = value.detach().cpu().contiguous()
    return result


def _normalize_for_target(state: Mapping[str, torch.Tensor], target: nn.Module) -> OrderedDict[str, torch.Tensor]:
    target_state = target.state_dict(keep_vars=True)
    target_keys = set(target_state)
    state = OrderedDict(state)
    if set(state) != target_keys:
        stripped = OrderedDict()
        if state and all(key.startswith("module.") for key in state):
            stripped = OrderedDict((key.removeprefix("module."), value) for key, value in state.items())
        if set(stripped) == target_keys:
            state = stripped
    if set(state) != target_keys:
        missing = sorted(target_keys - set(state))
        unexpected = sorted(set(state) - target_keys)
        raise ValueError(f"model full state is incompatible: missing={missing}, unexpected={unexpected}")
    for key, value in state.items():
        target_value = target_state[key]
        if tuple(value.shape) != tuple(target_value.shape):
            raise ValueError(
                f"model full state shape mismatch for {key!r}: expected {tuple(target_value.shape)}, "
                f"got {tuple(value.shape)}"
            )
    return state


def set_full_model_state(model: nn.Module, state_on_rank0, *, comm_context=None) -> None:
    """Set one canonical full state on every rank before or after wrapping.

    The source mapping is supplied only on rank zero.  Schema metadata is
    broadcast before values; FSDP2 delegates final DTensor placement to the
    locked PyTorch DCP state-dict setter.
    """

    if comm_context is not None and comm_context.is_initialized():
        rank = comm_context.get_global_rank()
        group = comm_context.get_group(CommMode.GLOBAL)
    elif dist.is_initialized():
        rank = dist.get_rank()
        group = dist.group.WORLD
    else:
        rank = 0
        group = None
    target = model.module if isinstance(model, DistributedDataParallel) else model
    metadata = [None]
    normalized = None
    if rank == 0:
        try:
            normalized = _normalize_for_target(state_on_rank0 or {}, target)
            metadata[0] = {
                "error": None,
                "keys": tuple(normalized),
                "shapes": tuple((key, tuple(value.shape)) for key, value in normalized.items()),
            }
        except Exception as exc:  # broadcast the failure before raising on every rank
            metadata[0] = {"error": str(exc)}
    if group is not None:
        dist.broadcast_object_list(metadata, src=0, group=group)
    if metadata[0]["error"] is not None:
        raise ValueError(metadata[0]["error"])

    if isinstance(target, FSDPModule):
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True)
        result = set_model_state_dict(
            target,
            dict(normalized) if rank == 0 else {},
            options=options,
        )
        if result is not None and (getattr(result, "missing_keys", None) or getattr(result, "unexpected_keys", None)):
            raise ValueError(
                f"model full state is incompatible: missing={result.missing_keys}, unexpected={result.unexpected_keys}"
            )
        return

    target_state = target.state_dict(keep_vars=True)
    normalized = normalized if rank == 0 else None
    loaded = OrderedDict()
    shapes = dict(metadata[0]["shapes"])
    for key in metadata[0]["keys"]:
        value = (
            normalized[key]
            if rank == 0
            else torch.empty(
                shapes[key],
                dtype=target_state[key].dtype,
                device=target_state[key].device,
            )
        )
        if rank == 0:
            value = value.to(device=target_state[key].device, dtype=target_state[key].dtype)
        if group is not None:
            dist.broadcast(value, src=0, group=group)
        loaded[key] = value
    missing, unexpected = target.load_state_dict(loaded, strict=True)
    if missing or unexpected:
        raise ValueError(f"model full state is incompatible: missing={missing}, unexpected={unexpected}")


def export_full_model(
    model: nn.Module, path: str | os.PathLike[str], *, format: str | None = None, comm_context=None
) -> None:
    """Export a canonical tensor-only model state with atomic rank-zero I/O."""

    path = Path(path)
    if format is None:
        format = "safetensors" if path.suffix.lower() == ".safetensors" else "torch"
    else:
        format = format.lower()
        if format in {"pt", "pth"}:
            format = "torch"
    if format not in {"torch", "safetensors"}:
        raise ValueError("model full-state format must be 'torch' or 'safetensors'")
    state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    canonical = OrderedDict((key, state[key].detach().cpu().contiguous()) for key in sorted(state))
    if comm_context is not None and comm_context.is_initialized():
        rank = comm_context.get_global_rank()
        group = comm_context.get_group(CommMode.GLOBAL)
    elif dist.is_initialized():
        rank = dist.get_rank()
        group = dist.group.WORLD
    else:
        rank = 0
        group = None
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                if format == "safetensors":
                    from safetensors.torch import save

                    handle.write(save(dict(canonical)))
                else:
                    torch.save(canonical, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
    if group is not None:
        dist.barrier(group=group)
