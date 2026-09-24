"""AdamW with FP32 master weights and moments for sharded DTensor parameters."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import torch
from torch.optim import _functional as functional


class MasterShadowAdamW(torch.optim.AdamW):
    """Keep model parameters public and update matching FP32 master shards."""

    def __init__(self, params: Any, **kwargs):
        super().__init__(list(params), **kwargs)
        self._validate_groups(self.param_groups)
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    self.state[param] = self._restore_parameter_state(param, {})

    @staticmethod
    def _validate_groups(groups):
        for group in groups:
            unsupported = [
                name for name in ("amsgrad", "capturable", "differentiable", "fused", "foreach") if group.get(name)
            ]
            if unsupported:
                raise ValueError("MasterShadowAdamW does not support " + ", ".join(unsupported))

    @staticmethod
    @torch.no_grad()
    def _restore_parameter_state(parameter, saved):
        """Import AdamW or master state without rounding through model precision."""
        from torch.distributed.tensor import DTensor, distribute_tensor

        if saved and not {"step", "exp_avg", "exp_avg_sq"} <= saved.keys():
            raise ValueError("incomplete AdamW state in master optimizer")
        state = copy.copy(saved)
        for name in ("master", "exp_avg", "exp_avg_sq"):
            value = saved.get(name)
            if value is None:
                state[name] = (
                    torch.empty_like(parameter, dtype=torch.float32).copy_(parameter.detach())
                    if name == "master"
                    else torch.zeros_like(parameter, dtype=torch.float32)
                )
                continue
            if not torch.is_tensor(value) or value.shape != parameter.shape:
                raise ValueError(f"invalid master optimizer {name} shape")
            value = value.detach().to(device=parameter.device, dtype=torch.float32, copy=True)
            if isinstance(parameter, DTensor) and not isinstance(value, DTensor):
                value = distribute_tensor(value.contiguous(), parameter.device_mesh, parameter.placements)
            if isinstance(parameter, DTensor) and (
                value.device_mesh != parameter.device_mesh or value.placements != parameter.placements
            ):
                raise ValueError(f"master optimizer {name} placement does not match parameter")
            state[name] = value
        step = saved.get("step", 0)
        if torch.is_tensor(step):
            if step.numel() != 1:
                raise ValueError("master optimizer step must be scalar")
            step = step.detach().to(device="cpu", dtype=torch.float32).reshape(()).clone()
        else:
            step = torch.tensor(step, dtype=torch.float32)
        state["step"] = step
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict casts state to the public model dtype;
        # master weights must never pass through that lossy conversion.
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            replacement = hook(self, state_dict)
            if replacement is not None:
                state_dict = replacement
        saved_groups = copy.deepcopy(state_dict["param_groups"])
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(current["params"]) for saved, current in zip(saved_groups, self.param_groups)
        ):
            raise ValueError("master optimizer parameter-group topology does not match")
        for group in saved_groups:
            # Execution backend belongs to the prepared runtime, not to the
            # checkpoint that supplied the numerical optimizer state.
            group.update(fused=False, foreach=False)
        self._validate_groups(saved_groups)
        state = defaultdict(dict)
        assigned = set()
        for saved, current in zip(saved_groups, self.param_groups):
            for key, parameter in zip(saved["params"], current["params"]):
                state[parameter] = self._restore_parameter_state(parameter, state_dict["state"].get(key, {}))
                assigned.add(key)
            saved["params"] = current["params"]
            if "param_names" in current and "param_names" not in saved:
                saved["param_names"] = current["param_names"]
        state.update({key: copy.deepcopy(value) for key, value in state_dict["state"].items() if key not in assigned})
        self.__setstate__({"state": state, "param_groups": saved_groups})
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            active = [parameter for parameter in group["params"] if parameter.grad is not None]
            if not active:
                continue
            if any(parameter.grad.is_sparse for parameter in active):
                raise RuntimeError("AdamW does not support sparse gradients")
            for parameter in active:
                state = self.state[parameter]
                # Cast one parameter at a time to avoid a second complete
                # FP32 gradient shard at the optimizer memory peak.
                functional.adamw(
                    [state["master"]],
                    [parameter.grad.to(dtype=torch.float32)],
                    [state["exp_avg"]],
                    [state["exp_avg_sq"]],
                    [],
                    [state["step"]],
                    foreach=False,
                    capturable=False,
                    differentiable=False,
                    fused=False,
                    amsgrad=False,
                    beta1=group["betas"][0],
                    beta2=group["betas"][1],
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    maximize=group["maximize"],
                )
                parameter.copy_(state["master"])
        return loss
