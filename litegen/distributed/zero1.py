"""Complete, name-keyed ZeRO-1 optimizer checkpoints.

Local snapshots do not consolidate optimizer state. Loads are collective: all
ranks validate before changing live state, then synchronize restored parameters.
Model buffers, RNG, schedulers and input progress remain application-owned.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

ZERO1_CHECKPOINT_FORMAT_VERSION = 1


def _cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _topology(model, optimizer):
    if isinstance(model, DDP):
        model = model.module
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    seen = set()
    for group in optimizer.param_groups:
        parameter_names = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None:
                raise ValueError("optimizer contains a parameter that is not owned by the model")
            if name in seen:
                raise ValueError(f"duplicate stable optimizer parameter name: {name}")
            seen.add(name)
            parameter_names.append(name)
        groups.append(
            {
                **_cpu_copy({k: v for k, v in group.items() if k != "params"}),
                "params": parameter_names,
            }
        )

    local = getattr(optimizer, "optim", optimizer)
    model_for_master = getattr(local, "_model_for_master", {})
    local_groups, parameters, masters, metadata = [], {}, {}, {}
    for group in local.param_groups:
        local_names = []
        for parameter in group["params"]:
            model_parameter = model_for_master.get(id(parameter), parameter)
            name = names.get(id(model_parameter))
            if name is None or name not in seen or name in parameters:
                raise ValueError("local optimizer partition does not match the prepared model")
            local_names.append(name)
            parameters[name] = parameter
            metadata[name] = {
                "shape": tuple(parameter.shape),
                "model_dtype": str(model_parameter.dtype),
                "optimizer_dtype": str(parameter.dtype),
            }
            if id(parameter) in model_for_master:
                masters[name] = (parameter, model_parameter)
        local_groups.append(local_names)
    group = getattr(optimizer, "process_group", None)
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(group=group) if distributed else int(getattr(optimizer, "rank", 0))
    world = dist.get_world_size(group=group) if distributed else 1
    return local, groups, local_groups, parameters, masters, metadata, rank, world


def _check_all_ranks(error, optimizer):
    """Exchange only small error messages, never optimizer tensors."""
    errors = [error]
    if dist.is_available() and dist.is_initialized():
        group = getattr(optimizer, "process_group", None)
        errors = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(errors, error, group=group)
    failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
    if failures:
        raise ValueError("Invalid ZeRO-1 checkpoint: " + "; ".join(failures))


def get_zero1_local_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    """Return an independent CPU snapshot of this rank, without collectives.

    Includes all owned master weights, even before Adam moments are initialized.
    Use the returned mapping with torch.save; every rank writes its own file.
    """
    local, groups, local_groups, parameters, masters, metadata, rank, world = _topology(model, optimizer)
    native = _cpu_copy(local.state_dict())
    named = _native_to_named(native, local_groups)
    snapshot = {
        "format_version": ZERO1_CHECKPOINT_FORMAT_VERSION,
        "state_type": "zero1_local",
        "rank": rank,
        "world_size": world,
        "param_groups": groups,
        "local_param_groups": local_groups,
        "parameter_metadata": metadata,
        "master_weights": {name: _cpu_copy(pair[0]) for name, pair in masters.items()},
        "optimizer_type": _optimizer_type(local),
        "optimizer_state_dict": native,
        "initialized_parameters": sorted(name for name, entry in named.items() if entry),
        # Read-only FQN view for diagnostics. Entries alias the native payload,
        # so this does not duplicate moment tensor storage.
        "state": named,
    }
    _validate_local(snapshot, (local, groups, local_groups, parameters, masters, metadata, rank, world))
    return snapshot


def _optimizer_type(optimizer):
    cls = type(optimizer)
    return f"{cls.__module__}.{cls.__qualname__}"


def _native_to_named(native, local_groups):
    """Preserve native extras/hooks, requiring the standard parameter-ID layout."""
    if not isinstance(native, Mapping) or not isinstance(native.get("state"), Mapping):
        raise ValueError("optimizer.state_dict() must contain a state mapping")
    saved_groups = native.get("param_groups", ())
    if len(saved_groups) != len(local_groups):
        raise ValueError("optimizer state_dict hooks changed parameter-group topology")
    result = {}
    index = 0
    for saved_group, names in zip(saved_groups, local_groups):
        ids = list(range(index, index + len(names)))
        if saved_group["params"] != ids:
            raise ValueError("optimizer state_dict hooks changed parameter IDs/order; a custom codec is required")
        for parameter_id, name in zip(ids, names):
            if parameter_id in native["state"]:
                result[name] = native["state"][parameter_id]
        index += len(names)
    return result


def _validate_local(state, topology):
    local, groups, local_groups, parameters, masters, metadata, rank, world = topology
    version = state.get("format_version")
    if version != ZERO1_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported ZeRO-1 local format_version: {version}")
    for key, expected in (
        ("state_type", "zero1_local"),
        ("rank", rank),
        ("world_size", world),
        ("local_param_groups", local_groups),
        ("parameter_metadata", metadata),
    ):
        if state.get(key) != expected:
            raise ValueError(f"{key} does not match the prepared optimizer")
    incoming_groups = state["param_groups"]
    if [g["params"] for g in incoming_groups] != [g["params"] for g in groups]:
        raise ValueError("stable optimizer state parameter groups do not match the prepared model")
    if len(local.param_groups) != len(incoming_groups):
        raise ValueError("local optimizer has a different parameter-group count")
    if state.get("optimizer_type") != _optimizer_type(local):
        raise ValueError("optimizer_type does not match the prepared optimizer")
    named = _native_to_named(state["optimizer_state_dict"], local_groups)
    if state.get("initialized_parameters") != sorted(name for name, entry in named.items() if entry):
        raise ValueError("initialized_parameters does not match optimizer state")
    native_groups = state["optimizer_state_dict"]["param_groups"]
    if set(named) - set(parameters):
        raise ValueError("optimizer state contains an unknown or non-local parameter name")
    if set(state.get("master_weights", {})) != set(masters):
        raise ValueError("missing or incompatible FP32 master weights; exact resume is not possible")
    for name, (master, _) in masters.items():
        value = state["master_weights"][name]
        if not torch.is_tensor(value) or value.shape != master.shape or value.dtype != master.dtype:
            raise ValueError(f"master weight shape/dtype mismatch for {name}")
    amsgrad = {
        name: bool(group.get("amsgrad", False)) for names, group in zip(local_groups, native_groups) for name in names
    }
    for name, entry in named.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"optimizer state for {name} must be a mapping")
        parameter = parameters[name]
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = entry.get(key)
            if value is not None and (
                not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != parameter.dtype
            ):
                raise ValueError(f"optimizer {key} shape/dtype mismatch for {name}")
        if entry and isinstance(local, torch.optim.AdamW):
            required = {"step", "exp_avg", "exp_avg_sq"}
            if amsgrad[name]:
                required.add("max_exp_avg_sq")
            if not required <= entry.keys():
                raise ValueError(f"incomplete Adam state for {name}")
            step = entry["step"]
            if torch.is_tensor(step):
                if step.ndim != 0 or step.dtype == torch.bool or step.is_complex():
                    raise ValueError(f"invalid Adam step for {name}")
                step = step.item()
            if (
                isinstance(step, bool)
                or not isinstance(step, (int, float))
                or not math.isfinite(step)
                or step < 0
                or step != int(step)
            ):
                raise ValueError(f"invalid Adam step for {name}")


@torch.no_grad()
def load_zero1_local_state(model: nn.Module, optimizer: torch.optim.Optimizer, state: Mapping) -> None:
    """Collectively restore rank-local state with unchanged topology/world size.

    Call on every rank at an optimizer boundary. Validation is collective and
    occurs before live tensors are changed. Restored master weights are copied
    to their model parameters and the optimizer's bounded parameter sync makes
    those values visible on all ranks. Load application-owned model state first.
    """
    error = None
    topology = None
    try:
        topology = _topology(model, optimizer)
        _validate_local(state, topology)
    except Exception as exc:
        error = str(exc)
    _check_all_ranks(error, optimizer)
    local, groups, local_groups, parameters, masters, _, _, _ = topology
    error = None
    try:
        native = state["optimizer_state_dict"]
        optimizer.zero_grad(set_to_none=True)
        local.load_state_dict(native)
        for group, saved_group in zip(optimizer.param_groups, state["param_groups"]):
            group.update({k: copy.deepcopy(v) for k, v in saved_group.items() if k != "params"})
        for name, (master, model_parameter) in masters.items():
            master.copy_(state["master_weights"][name])
            model_parameter.copy_(master)
        if hasattr(optimizer, "_all_state_dicts"):
            optimizer._all_state_dicts = []
    except Exception as exc:
        error = str(exc)
    # No rank enters parameter synchronization if a peer failed its local
    # optimizer restore; otherwise the healthy ranks would hang in a collective.
    _check_all_ranks(error, optimizer)
    sync = getattr(optimizer, "_sync_params", None)
    if callable(sync):
        sync()


def gather_zero1_state(model: nn.Module, optimizer: torch.optim.Optimizer) -> Mapping | None:
    """Collect a complete, stable-name checkpoint on group rank zero.

    This explicitly materializes full state and is intended for export. Large
    training checkpoints should use get_zero1_local_state on every rank.
    """
    error = None
    local = None
    try:
        local = get_zero1_local_state(model, optimizer)
    except Exception as exc:
        error = str(exc)
    _check_all_ranks(error, optimizer)
    group = getattr(optimizer, "process_group", None)
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank(group=group)
        gathered = [None] * dist.get_world_size(group=group) if rank == 0 else None
        dst = dist.get_global_rank(group, 0) if group is not None else 0
        dist.gather_object(local, gathered, dst=dst, group=group)
    else:
        rank = 0
        gathered = [local]
    result = None
    error = None
    if rank == 0:
        try:
            result = {
                "format_version": ZERO1_CHECKPOINT_FORMAT_VERSION,
                "state_type": "zero1_full",
                "world_size": local["world_size"],
                "param_groups": local["param_groups"],
                "shards": gathered,
                "state": {},
                "master_weights": {},
                "parameter_metadata": {},
            }
            for shard in gathered:
                for key in ("state", "master_weights", "parameter_metadata"):
                    if result[key].keys() & shard[key].keys():
                        raise ValueError(f"duplicate parameter ownership in gathered {key}")
                    result[key].update(shard[key])
        except Exception as exc:
            error = str(exc)
    _check_all_ranks(error, optimizer)
    return result


def load_zero1_state(model: nn.Module, optimizer: torch.optim.Optimizer, state: Mapping) -> None:
    """Collectively restore a full name-keyed checkpoint supplied on every rank."""
    error = None
    shard = None
    try:
        topology = _topology(model, optimizer)
        _, groups, _, _, _, _, rank, world = topology
        version = state.get("format_version")
        if version != ZERO1_CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"unsupported ZeRO-1 full format_version: {version}")
        if state.get("state_type") != "zero1_full":
            raise ValueError("state_type is not a full ZeRO-1 checkpoint")
        if [g["params"] for g in state["param_groups"]] != [g["params"] for g in groups]:
            raise ValueError("stable optimizer state parameter groups do not match the prepared model")
        global_names = {name for group in groups for name in group["params"]}
        if set(state["state"]) - global_names:
            raise ValueError("stable optimizer state contains an unknown parameter name")
        if state.get("world_size") != world:
            raise ValueError("world_size does not match the prepared optimizer")
        shards = state["shards"]
        if len(shards) != world or [s.get("rank") for s in shards] != list(range(world)):
            raise ValueError("full checkpoint has incomplete/duplicate rank shards")
        shard = shards[rank]
    except Exception as exc:
        error = str(exc)
    _check_all_ranks(error, optimizer)
    load_zero1_local_state(model, optimizer, shard)


def save_zero1_checkpoint(model, optimizer, path, *, state_format="local"):
    """Save through the filesystem codec while preserving the public API."""
    from .zero1_checkpoint import save_zero1_checkpoint as save

    return save(model, optimizer, path, state_format=state_format)


def load_zero1_checkpoint(model, optimizer, path):
    """Load through the filesystem codec while preserving the public API."""
    from .zero1_checkpoint import load_zero1_checkpoint as load

    return load(model, optimizer, path)
