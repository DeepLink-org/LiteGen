"""Master-parameter AdamW implementation used by LiteGen ZeRO-1."""

import time

import torch

from ..utils.profiling import profile_steps_enabled
from .flat_storage import FlatGroupStorage
from .master_param import clear_master_grads, copy_grads_to_masters, copy_masters_to_model

__all__ = ["MasterParamAdamW", "_configured_master_optimizer", "_cast_optimizer_state"]


class MasterParamAdamW(torch.optim.AdamW):
    """AdamW which updates rank-local FP32 (or BF16 legacy) master shadows.

    ZeroRedundancyOptimizer owns the model parameters exposed by DDP, but its
    local optimizer only sees the partition assigned to the current rank.  We
    replace those local parameters with detached master shadows and copy the
    updated values back before ZRO broadcasts model parameters.  This mirrors
    DeepSpeed's ``bf16_master_weights_and_grads=false`` path without creating
    a full-world optimizer copy.
    """

    master_dtype = torch.float32

    def __init__(self, params, *args, **kwargs):
        if "foreach" not in kwargs and kwargs.get("fused") is not True:
            kwargs["foreach"] = True
        super().__init__(params, *args, **kwargs)
        unsupported = [
            name
            for name in ("capturable", "differentiable")
            if any(bool(group.get(name, False)) for group in self.param_groups)
        ]
        if unsupported:
            names = ", ".join(f"{name}=True" for name in unsupported)
            raise ValueError(f"LiteGen ZeRO-1 master AdamW does not support {names}; use the default False values")
        self._model_for_master = {}
        self._master_for_model = {}
        self._master_by_id = {}
        self._grad_buffers = {}
        self._flat_master_buffers = []
        # FP32 gradients are created lazily for the local shard immediately
        # before optimizer.step() and released afterwards.  Keeping this
        # buffer alive from prepare() would add one extra local FP32 shard to
        # the forward peak (DeepSpeed only materializes it after backward).
        self._flat_grad_buffers = []
        self._flat_state_buffers = []
        self._flat_metadata = []
        self.last_step_timing = None
        self._flat_storage = []
        self._flat_model_layout = {}
        self._zero1_flat_grad_ready = False
        self._zero1_ready_model_ids = set()
        for group in self.param_groups:
            model_params = list(group["params"])
            group_index = len(self._flat_storage)
            storage = FlatGroupStorage(model_params, master_dtype=self.master_dtype)
            self._flat_storage.append(storage)
            masters = storage.master_params
            self._flat_master_buffers.append(storage.master)
            self._flat_grad_buffers.append(None)
            self._flat_state_buffers.append(None)
            group_metadata = storage.metadata
            offset = 0
            for model_param, master in zip(model_params, masters):
                self._model_for_master[id(master)] = model_param
                self._master_for_model[id(model_param)] = master
                self._master_by_id[id(master)] = master
                self._flat_model_layout[id(model_param)] = (group_index, offset, model_param.numel())
                # The view is installed by _ensure_flat_grad_buffer() once a
                # backward pass has produced gradients for this local shard.
                self._grad_buffers[id(master)] = None
                offset += model_param.numel()
            group["params"] = masters
            self._flat_metadata.append(group_metadata)
        self._flat_enabled = not any(bool(group.get("amsgrad", False)) for group in self.param_groups)

    @torch.no_grad()
    def zero1_flat_grad_target(self, model_param):
        group_index, offset, numel = self._flat_model_layout[id(model_param)]
        storage = self._flat_storage[group_index]
        flat_grad = storage.ensure_grad()
        self._flat_grad_buffers[group_index] = flat_grad
        return flat_grad[offset : offset + numel]

    @torch.no_grad()
    def set_zero1_flat_grad_ready(self, model_ids):
        self._zero1_ready_model_ids = set(model_ids)
        self._zero1_flat_grad_ready = True

    @torch.no_grad()
    def zero1_flat_grad_buffers(self):
        """Live FP32 flat gradient buffers holding this rank's reduced shard.

        The ZeRO-1 engine writes reduce-scattered gradients straight into these
        buffers, so global gradient clipping must read and scale them here
        rather than the model-side ``parameter.grad``, which still holds the
        un-reduced local gradient and is not what AdamW consumes.
        """

        return [flat_grad for flat_grad in self._flat_grad_buffers if flat_grad is not None]

    @torch.no_grad()
    def step(self, closure=None):
        engine = getattr(self, "_litegen_zero1_engine", None)
        if engine is not None and not engine._backward_finalized:
            engine.finalize_backward()
        # ZRO replaces ``param_groups`` with this rank's local shard.  Only
        # copy gradients for that shard; walking the pre-partition mapping
        # makes every rank clone gradients for the complete 6B model.
        local_masters = [master for group in self.param_groups for master in group["params"]]
        profile = profile_steps_enabled()
        if profile and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self._ensure_flat_grad_buffers()
        if not self._zero1_flat_grad_ready:
            copy_grads_to_masters(local_masters, self._model_for_master, self._grad_buffers)
        elif not self._flat_enabled:
            # AMSGrad uses native AdamW, which reads master.grad rather than
            # our flat buffers directly. Reduction has released model.grad;
            # bind only the masters with a reduced gradient for this step.
            # One AMSGrad group selects this fallback for every local group.
            for master in local_masters:
                model_parameter = self._model_for_master[id(master)]
                master.grad = (
                    self._grad_buffers[id(master)] if id(model_parameter) in self._zero1_ready_model_ids else None
                )
        if profile and torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        if closure is not None:
            with torch.enable_grad():
                closure()
        result = self._flat_adamw_step(local_masters) if self._flat_enabled else super().step(closure=None)
        if profile and torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        copy_masters_to_model(local_masters, self._model_for_master)
        if profile and torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        self._release_flat_grad_buffers(local_masters)
        self.last_step_timing = (
            {
                "grad_cast": t1 - t0,
                "optimizer_update": t2 - t1,
                "parameter_writeback": t3 - t2,
                "total": t3 - t0,
            }
            if profile
            else None
        )
        return result

    @torch.no_grad()
    def _ensure_flat_grad_buffers(self):
        """Allocate local FP32 gradient flats only at the optimizer boundary."""
        for group_index, group in enumerate(self.param_groups):
            params = list(group["params"])
            if not params:
                continue
            flat_grad = self._flat_grad_buffers[group_index]
            if flat_grad is None:
                flat_grad = self._flat_storage[group_index].ensure_grad()
                self._flat_grad_buffers[group_index] = flat_grad
            # Rebind the per-master views unconditionally.  On the ZeRO-1 flat
            # path the engine allocates this very buffer through
            # zero1_flat_grad_target() during finalize_backward, so the buffer
            # can already exist while no view has ever been installed.
            # Returning early on a non-None buffer therefore left
            # ``_grad_buffers`` holding None and handed AdamW a null gradient.
            offset = 0
            for master in params:
                numel = master.numel()
                self._grad_buffers[id(master)] = flat_grad[offset : offset + numel].view_as(master)
                offset += numel

    @torch.no_grad()
    def _release_flat_grad_buffers(self, local_masters):
        """Drop FP32 gradient storage after the local optimizer has consumed it."""
        for master in local_masters:
            master.grad = None
            self._grad_buffers[id(master)] = None
        for group_index, flat_grad in enumerate(self._flat_grad_buffers):
            if flat_grad is not None:
                self._flat_grad_buffers[group_index] = None
                self._flat_storage[group_index].release_grad()
        self._zero1_flat_grad_ready = False
        self._zero1_ready_model_ids.clear()

    def state_dict(self):
        state = super().state_dict()
        state["litegen_flat_metadata"] = self._flat_metadata
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        metadata = state_dict.get("litegen_flat_metadata")
        optimizer_state = {key: value for key, value in state_dict.items() if key != "litegen_flat_metadata"}
        if metadata is not None and metadata != self._flat_metadata:
            raise ValueError("master optimizer flat metadata does not match the prepared layout")
        saved_groups = optimizer_state["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(current["params"]) for saved, current in zip(saved_groups, self.param_groups)
        ):
            raise ValueError("master optimizer parameter-group topology does not match")
        # Load hooks may replace/transform state. Preserve their native behavior
        # through the fallback; the bounded-memory guarantee covers the normal
        # WAM master optimizer without transforming load hooks or AMSGrad.
        stream_flat = (
            not self._optimizer_load_state_dict_pre_hooks
            and not self._optimizer_load_state_dict_post_hooks
            and not any(bool(group.get("amsgrad", False)) for group in saved_groups)
        )
        if stream_flat:
            # Validate all moment layouts before modifying any resident buffers.
            for saved, current in zip(saved_groups, self.param_groups):
                for parameter_id, parameter in zip(saved["params"], current["params"]):
                    entry = optimizer_state["state"].get(parameter_id, {})
                    if entry:
                        if not {"step", "exp_avg", "exp_avg_sq"} <= entry.keys():
                            raise ValueError("incomplete Adam state in master optimizer")
                        for key in ("exp_avg", "exp_avg_sq"):
                            value = entry[key]
                            if (
                                not torch.is_tensor(value)
                                or value.shape != parameter.shape
                                or value.dtype != parameter.dtype
                            ):
                                raise ValueError(f"invalid master optimizer {key} shape/dtype")
            staged = dict(optimizer_state["state"])
            for group_index, (saved, current) in enumerate(zip(saved_groups, self.param_groups)):
                storage = self._flat_storage[group_index]
                if not any(optimizer_state["state"].get(pid) for pid in saved["params"]):
                    storage.state = None
                    self._flat_state_buffers[group_index] = None
                    continue
                # Reuse hot-restore buffers. A CPU->CUDA copy writes directly to
                # the target view, never allocating a second CUDA moment shard.
                buffers = storage.ensure_state()
                self._flat_state_buffers[group_index] = buffers
                offset = 0
                for pid, parameter in zip(saved["params"], current["params"]):
                    entry = optimizer_state["state"].get(pid, {})
                    count = parameter.numel()
                    if entry:
                        staged[pid] = dict(entry)
                    for key, flat in zip(("exp_avg", "exp_avg_sq"), buffers):
                        view = flat[offset : offset + count].view_as(parameter)
                        if entry:
                            view.copy_(entry[key])
                            staged[pid][key] = view
                        else:
                            view.zero_()
                    offset += count
            optimizer_state = {**optimizer_state, "state": staged}
        result = super().load_state_dict(optimizer_state)
        self._flat_enabled = not any(bool(group.get("amsgrad", False)) for group in self.param_groups)
        if stream_flat:
            return result
        if metadata is not None:
            self._flat_metadata = metadata
        # The functional flat path does not read the per-parameter tensors
        # installed by Optimizer.load_state_dict().  Materialize those loaded
        # moments into the resident flat state immediately, otherwise the
        # first step would replace them with zero-initialized flat views.
        for group_index, group in enumerate(self.param_groups):
            params = list(group["params"])
            if not params:
                continue
            # Restore each parameter's own Adam step, including unused params.
            # Clear old slices so loading a pre-step snapshot resets moments.
            storage = self._flat_storage[group_index]
            if not any("exp_avg" in self.state.get(parameter, {}) for parameter in params):
                storage.state = None
                self._flat_state_buffers[group_index] = None
                continue
            storage.state = None
            exp_avg_flat, exp_avg_sq_flat = storage.ensure_state()
            offset = 0
            for parameter in params:
                numel = parameter.numel()
                state = self.state.get(parameter, {})
                if "exp_avg" in state:
                    exp_avg_flat[offset : offset + numel].copy_(state["exp_avg"].reshape(-1))
                if "exp_avg_sq" in state:
                    exp_avg_sq_flat[offset : offset + numel].copy_(state["exp_avg_sq"].reshape(-1))
                if "exp_avg" in state:
                    state["exp_avg"] = exp_avg_flat[offset : offset + numel].view_as(parameter)
                if "exp_avg_sq" in state:
                    state["exp_avg_sq"] = exp_avg_sq_flat[offset : offset + numel].view_as(parameter)
                offset += numel
            self._flat_state_buffers[group_index] = (exp_avg_flat, exp_avg_sq_flat)
        return result

    @torch.no_grad()
    def _flat_adamw_step(self, local_masters):
        """Run AdamW over local flat moment buffers using the functional API."""
        from torch.optim import _functional as functional

        cursor = 0
        for group_index, group in enumerate(self.param_groups):
            params = list(group["params"])
            if not params:
                continue
            total_numel = sum(parameter.numel() for parameter in params)
            storage = self._flat_storage[group_index]
            state_buffers = storage.ensure_state()
            self._flat_state_buffers[group_index] = state_buffers
            exp_avg_flat, exp_avg_sq_flat = state_buffers
            active_params, exp_avgs, exp_avg_sqs, grads = [], [], [], []
            state_steps = []
            offset = 0
            for parameter in params:
                numel = parameter.numel()
                exp_avg = exp_avg_flat[offset : offset + numel].view_as(parameter)
                exp_avg_sq = exp_avg_sq_flat[offset : offset + numel].view_as(parameter)
                state = self.state[parameter]
                model_parameter = self._model_for_master[id(parameter)]
                if model_parameter.grad is None and id(model_parameter) not in self._zero1_ready_model_ids:
                    offset += numel
                    continue
                state.setdefault("step", torch.zeros((), dtype=torch.float32, device=parameter.device))
                state["exp_avg"] = exp_avg
                state["exp_avg_sq"] = exp_avg_sq
                active_params.append(parameter)
                exp_avgs.append(exp_avg)
                exp_avg_sqs.append(exp_avg_sq)
                grads.append(self._grad_buffers[id(parameter)])
                state_steps.append(state["step"])
                offset += numel
            # PyTorch copies defaults into every group, including explicit
            # None values. Treat None as unset so the selected backend wins.
            use_fused = bool(_group_option(group, "fused", self.defaults, False))
            use_foreach = _group_option(group, "foreach", self.defaults, True)
            functional.adamw(
                active_params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                [],
                state_steps,
                foreach=False if use_fused else use_foreach,
                capturable=False,
                differentiable=False,
                fused=use_fused,
                amsgrad=bool(group.get("amsgrad", False)),
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=bool(group.get("maximize", False)),
            )
            cursor += total_numel
        return None

    def zero_grad(self, set_to_none: bool = True):
        # ZRO calls zero_grad on its exposed model parameters.  Clear both
        # sides so callers using set_to_none=False retain PyTorch semantics.
        clear_master_grads(self._master_for_model, set_to_none=set_to_none)
        return super().zero_grad(set_to_none=set_to_none)


def _group_option(group, name, defaults, fallback):
    """Read an optimizer option, treating an explicit None as "unset".

    torch stamps every default onto every param group, so a caller that never
    passed ``fused``/``foreach`` still produces groups containing those keys
    with value None.  A plain ``group.get(name, default)`` therefore returns
    None rather than the default.
    """

    value = group.get(name)
    if value is None:
        value = defaults.get(name)
    return fallback if value is None else value


def _configured_master_optimizer(master_dtype):
    """Create a picklable optimizer class with a fixed master dtype."""

    return type(
        "MasterParamAdamW",
        (MasterParamAdamW,),
        {"master_dtype": master_dtype},
    )


def _cast_optimizer_state(value, dtype):
    if torch.is_tensor(value) and value.is_floating_point():
        return value.to(dtype=dtype)
    if isinstance(value, dict):
        return {key: _cast_optimizer_state(item, dtype) for key, item in value.items()}
    if isinstance(value, list):
        return [_cast_optimizer_state(item, dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(_cast_optimizer_state(item, dtype) for item in value)
    return value
