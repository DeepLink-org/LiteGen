"""Optimizer construction and execution options shared by parallel strategies."""

import copy
import inspect
import warnings
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn


def backend_options(backend):
    if backend not in {"single_tensor", "foreach", "fused"}:
        raise ValueError(f"Unknown optimizer backend: {backend}")
    # "single_tensor" pins both kernel flags off: torch 2.10's foreach AdamW is
    # not bit-identical to the single-tensor loop, and the sharded strategies'
    # parity guarantees are defined against the non-foreach kernel.  "foreach"
    # and "fused" each pin only their own flag so rebuilt groups never gain
    # keys the caller's own optimizer does not carry.
    if backend == "single_tensor":
        return {"fused": False, "foreach": False}
    if backend == "foreach":
        return {"foreach": True}
    return {"fused": True}


def supported_defaults(optimizer_cls, defaults):
    parameters = inspect.signature(optimizer_cls.__init__).parameters.values()
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return dict(defaults)
    names = {parameter.name for parameter in parameters}
    return {name: value for name, value in defaults.items() if name in names}


def execution_options(optimizer_cls, backend):
    options = backend_options(backend)
    supported = supported_defaults(optimizer_cls, options)
    if any(value and name not in supported for name, value in options.items()):
        raise ValueError(f"optimizer {optimizer_cls.__name__} does not support backend={backend!r}")
    return supported


def apply_backend(optimizer, backend):
    """Execution flags belong to the current run, including after state restore."""
    target = getattr(optimizer, "optim", optimizer)
    options = execution_options(type(target), backend)
    for candidate in (optimizer, target) if target is not optimizer else (optimizer,):
        candidate.defaults.update(options)
        for group in candidate.param_groups:
            group.update(options)
    # ZRO's outer state includes None for parameters owned by other ranks.
    # Step tensors belong to the local optimizer and follow its execution mode.
    for group in target.param_groups:
        for parameter in group["params"]:
            state = target.state.get(parameter, {})
            step = state.get("step")
            if torch.is_tensor(step):
                device = parameter.device if options.get("fused") or group.get("capturable") else "cpu"
                state["step"] = step.to(device)


def backend_matches(optimizer, backend):
    options = execution_options(type(optimizer), backend)
    return all(bool(group.get(name)) == value for group in optimizer.param_groups for name, value in options.items())


@dataclass
class OptimizerSpec:
    optimizer_cls: type
    defaults: dict
    groups: tuple
    state: dict | None


def capture_optimizer(optimizer, *, capture_state=True):
    groups = []
    parameter_ids = set()
    for group in optimizer.param_groups:
        parameters = tuple(group["params"])
        if not parameters:
            raise ValueError("optimizer parameter group must not be empty")
        if not all(isinstance(parameter, nn.Parameter) for parameter in parameters):
            raise ValueError("optimizer parameter groups must contain torch.nn.Parameter objects")
        if any(id(parameter) in parameter_ids for parameter in parameters):
            raise ValueError("optimizer parameter appears in more than one parameter group")
        parameter_ids.update(id(parameter) for parameter in parameters)
        copied = {key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
        copied["params"] = parameters
        groups.append(copied)
    return OptimizerSpec(
        type(optimizer),
        supported_defaults(type(optimizer), optimizer.defaults),
        tuple(groups),
        optimizer.state_dict() if capture_state else None,
    )


def map_param_groups(groups, prepared_objects, trainable_ids):
    mapped_groups = []
    mapped_ids = set()
    for group in groups:
        parameters = []
        for parameter in group["params"]:
            mapped = prepared_objects.get(id(parameter), parameter)
            if mapped.is_meta:
                raise ValueError("optimizer contains a meta parameter; prepare the model first")
            if id(mapped) not in trainable_ids:
                raise ValueError("optimizer parameter is not owned by a trainable prepared model")
            if id(mapped) in mapped_ids:
                raise ValueError("optimizer parameter appears in more than one parameter group")
            mapped_ids.add(id(mapped))
            parameters.append(mapped)
        mapped_groups.append({**group, "params": parameters})
    return mapped_groups


def resolve_master_weights(parameters, optimization):
    """Return whether an optimizer over ``parameters`` keeps FP32 master weights.

    The decision follows the dtype the prepared parameters are stored in:
    ``prepare`` keeps a model's own dtype unless ``precision.cast_model``
    converts it. FP32 parameters already are their own master copy, so master
    weights are built only when a bf16 or fp16 parameter is present, and then
    for every parameter.
    """

    if not optimization.optimizer.fp32_master_weights:
        return False
    if not any(parameter.dtype in {torch.bfloat16, torch.float16} for parameter in parameters):
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            warnings.warn(
                "optimizer.fp32_master_weights=true has no effect because no optimizer parameter "
                "is stored in bf16 or fp16; the parameters already provide FP32 optimizer storage.",
                RuntimeWarning,
                stacklevel=3,
            )
        return False
    strategy = optimization.parallel.strategy
    if strategy not in {"zero1", "fsdp2", "hsdp"}:
        raise ValueError("FP32 master weights require zero1, fsdp2, or hsdp")
    if strategy in {"fsdp2", "hsdp"} and optimization.optimizer.backend != "single_tensor":
        raise ValueError("FSDP2 FP32 master weights require optimizer.backend='single_tensor'")
    return True


def validate_optimizer(optimizer_cls, defaults, groups, optimization, master):
    """Validate the optimizer before it is built over the prepared parameters."""
    execution_options(optimizer_cls, optimization.optimizer.backend)
    if not master:
        return
    if optimizer_cls is not torch.optim.AdamW:
        raise ValueError("FP32 master weights support torch.optim.AdamW only; set optimizer.fp32_master_weights=false")
    unsupported = {"capturable", "differentiable"}
    if optimization.parallel.strategy in {"fsdp2", "hsdp"}:
        unsupported.add("amsgrad")
    for name in sorted(unsupported):
        if any(bool(group.get(name, defaults.get(name, False))) for group in groups):
            raise ValueError(f"{optimization.parallel.strategy} FP32 master AdamW does not support {name}=True")


def prepare_fsdp2_optimizer(template, optimization, master, prepared_objects, trainable_ids):
    """Create an Adam/AdamW bound to the final FSDP2 parameters."""

    optimizer_cls, defaults, groups, state_dict = (
        template.optimizer_cls,
        template.defaults,
        template.groups,
        template.state,
    )
    mapped_groups = map_param_groups(groups, prepared_objects, trainable_ids)
    validate_optimizer(optimizer_cls, defaults, mapped_groups, optimization, master)
    options = backend_options(optimization.optimizer.backend)
    defaults = {**defaults, **options}
    for group in mapped_groups:
        group.update(options)
    if master:
        from .master_shadow import MasterShadowAdamW

        prepared = MasterShadowAdamW(mapped_groups, **defaults)
    else:
        prepared = optimizer_cls(mapped_groups, **defaults)
    if state_dict is not None and state_dict["state"]:
        from torch.distributed.tensor import DTensor, distribute_tensor

        source_groups = state_dict["param_groups"]
        if len(source_groups) != len(groups):
            raise ValueError("optimizer state has a different parameter-group count after FSDP2 preparation")
        for source_group, original_group, mapped_group in zip(source_groups, groups, mapped_groups):
            if len(source_group["params"]) != len(original_group["params"]):
                raise ValueError("optimizer state parameter groups do not match the prepared model")
            for source_id, prepared_parameter in zip(source_group["params"], mapped_group["params"]):
                source_state = state_dict["state"].get(source_id)
                if source_state is None:
                    continue
                converted_state = {}
                for key, value in source_state.items():
                    if not torch.is_tensor(value):
                        converted_state[key] = copy.deepcopy(value)
                    elif isinstance(prepared_parameter, DTensor) and tuple(value.shape) == tuple(
                        prepared_parameter.shape
                    ):
                        converted_state[key] = distribute_tensor(
                            value.to(device=prepared_parameter.device).contiguous(),
                            device_mesh=prepared_parameter.device_mesh,
                            placements=prepared_parameter.placements,
                        )
                    else:
                        converted_state[key] = value.to(device=prepared_parameter.device)
                prepared.state[prepared_parameter] = (
                    prepared._restore_parameter_state(prepared_parameter, converted_state)
                    if master
                    else converted_state
                )
    apply_backend(prepared, optimization.optimizer.backend)
    warnings.warn(
        "prepare() returned a new optimizer; bind schedulers to the returned optimizer",
        UserWarning,
        stacklevel=3,
    )
    return prepared


def prepare_rebuilt_optimizer(template, optimization, prepared_objects, trainable_ids):
    """Rebuild an ordinary optimizer with the resolved system options."""

    optimizer_cls, defaults, groups, state_dict = (
        template.optimizer_cls,
        template.defaults,
        template.groups,
        template.state,
    )
    mapped_groups = map_param_groups(groups, prepared_objects, trainable_ids)

    options = execution_options(optimizer_cls, optimization.optimizer.backend)
    defaults = {**defaults, **options}
    for group in mapped_groups:
        group.update(options)
    prepared = optimizer_cls(mapped_groups, **defaults)
    if state_dict["state"]:
        prepared.load_state_dict(state_dict)
    apply_backend(prepared, optimization.optimizer.backend)
    warnings.warn(
        "prepare() returned a new optimizer; bind schedulers to the returned optimizer",
        UserWarning,
        stacklevel=3,
    )
    return prepared


def load_zero1_master_state(prepared, groups, mapped_groups, state_dict):
    """Restore pre-prepare optimizer state onto this rank's master shadows.

    State is re-keyed into the local optimizer's own index space because
    ``MasterParamAdamW.load_state_dict`` is what materializes loaded
    moments into the resident flat buffers; assigning ``optim.state``
    directly would be discarded on the first step.  Parameters owned by
    other ranks are intentionally left to their owner.
    """

    from .master_optimizer import _cast_optimizer_state

    source_groups = state_dict["param_groups"]
    if len(source_groups) != len(groups):
        raise ValueError("optimizer state has a different parameter-group count after ZeRO-1 preparation")
    source_by_model_id = {}
    for source_group, original_group, mapped_group in zip(source_groups, groups, mapped_groups):
        if len(source_group["params"]) != len(original_group["params"]):
            raise ValueError("optimizer state parameter groups do not match the prepared model")
        for source_id, prepared_parameter in zip(source_group["params"], mapped_group["params"]):
            source_state = state_dict["state"].get(source_id)
            if source_state is not None:
                source_by_model_id[id(prepared_parameter)] = source_state

    local_optimizer = prepared.optim
    model_for_master = getattr(local_optimizer, "_model_for_master", {})
    local_state = {}
    local_groups = []
    index = 0
    for group in local_optimizer.param_groups:
        group_indices = []
        for parameter in group["params"]:
            model_parameter = model_for_master.get(id(parameter), parameter)
            source_state = source_by_model_id.get(id(model_parameter))
            if source_state is not None:
                local_state[index] = _cast_optimizer_state(copy.deepcopy(source_state), parameter.dtype)
            group_indices.append(index)
            index += 1
        local_group = {key: value for key, value in group.items() if key != "params"}
        local_group["params"] = group_indices
        local_groups.append(local_group)
    if local_state:
        local_optimizer.load_state_dict({"state": local_state, "param_groups": local_groups})
