from collections import OrderedDict

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate
from torch.nn.parallel import DistributedDataParallel as DDP


def _unwrap(model):
    return model.module if isinstance(model, DDP) else model


def partition_params(model, num_partitions, return_dict=False):
    model = _unwrap(model)
    params = dict(model.named_parameters(remove_duplicate=False))
    groups, seen = [], set()
    for name in sorted(params):
        if name in seen:
            continue
        p = params[name]
        key = (p.untyped_storage().data_ptr(), p.storage_offset(), tuple(p.shape), tuple(p.stride()), p.dtype)
        names = [
            n
            for n in sorted(params)
            if (
                params[n].untyped_storage().data_ptr(),
                params[n].storage_offset(),
                tuple(params[n].shape),
                tuple(params[n].stride()),
                params[n].dtype,
            )
            == key
        ]
        seen.update(names)
        groups.append([(n, params[n]) for n in names])
    out = [{} if return_dict else [] for _ in range(num_partitions)]
    loads = [0] * num_partitions
    for items in groups:
        owner = min(range(num_partitions), key=lambda i: (loads[i], i))
        if return_dict:
            out[owner].update(items)
        else:
            out[owner].extend(p for _, p in items)
        loads[owner] += items[0][1].numel()
    return out


class ShardedEMA:
    def __init__(self, model: nn.Module, *, group=None, device: torch.device):
        if isinstance(model, DDP):
            model = model.module
        self.group = group
        self.rank = dist.get_rank(group) if dist.is_initialized() else 0
        self.world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        self.device = torch.device(device)
        self._fsdp2 = isinstance(model, FSDPModule)
        if self._fsdp2:
            self._init_fsdp2(model)
            return
        if hasattr(model, "_fsdp_wrapped_module") or type(model).__name__.startswith("FullyShardedDataParallel"):
            raise NotImplementedError("FSDP1 wrappers are not supported by ShardedEMA")
        state = model.state_dict(keep_vars=True)
        params = dict(model.named_parameters(remove_duplicate=False))
        self._param_names = tuple(sorted(params))
        self._buffer_names = tuple(sorted(k for k in state if k not in params))
        self._trainable = {n for n, p in params.items() if p.requires_grad}
        groups, seen = [], set()
        for name in self._param_names:
            if name in seen:
                continue
            p = params[name]
            key = (p.untyped_storage().data_ptr(), p.storage_offset(), tuple(p.shape), tuple(p.stride()), p.dtype)
            names = tuple(
                n
                for n in self._param_names
                if (
                    params[n].untyped_storage().data_ptr(),
                    params[n].storage_offset(),
                    tuple(params[n].shape),
                    tuple(params[n].stride()),
                    params[n].dtype,
                )
                == key
            )
            seen.update(names)
            groups.append(names)
        self._owners = {}
        loads = [0] * self.world_size
        for names in groups:
            owner = min(range(self.world_size), key=lambda i: (loads[i], i))
            for n in names:
                self._owners[n] = owner
            loads[owner] += params[names[0]].numel()
        self.param_shard = OrderedDict(
            (n, params[n].detach().clone().to(self.device)) for n in self._param_names if self._owners[n] == self.rank
        )
        self.buffer_shard = OrderedDict((n, state[n].detach().clone().to(self.device)) for n in self._buffer_names)
        self._fsdp2_layout = {}

    def _init_fsdp2(self, model):
        params = dict(model.named_parameters(remove_duplicate=False))
        state = model.state_dict(keep_vars=True)
        canonical = {}
        aliases = {}
        for name in sorted(params):
            key = id(params[name])
            if key not in canonical:
                canonical[key] = name
            aliases.setdefault(canonical[key], []).append(name)
        self._param_aliases = {names[0]: tuple(names) for names in aliases.values()}
        self._param_names = tuple(sorted(self._param_aliases))
        self._buffer_names = tuple(sorted(name for name in state if name not in params))
        self._trainable = {name for name in self._param_names if params[name].requires_grad}
        self._owners = {}
        self.param_shard = OrderedDict()
        self._fsdp2_layout = {}
        for name in self._param_names:
            parameter = params[name]
            if not isinstance(parameter, DTensor):
                raise TypeError(f"FSDP2 parameter {name!r} is not a DTensor")
            self.param_shard[name] = parameter.to_local().detach().clone().to(self.device)
            self._fsdp2_layout[name] = (
                parameter.device_mesh,
                tuple(parameter.placements),
                torch.Size(parameter.shape),
                tuple(parameter.stride()),
            )
        self.buffer_shard = OrderedDict(
            (name, state[name].detach().clone().to(self.device)) for name in self._buffer_names
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError("ShardedEMA stores EMA state only and does not provide an executable forward()")

    __call__ = forward

    @torch.no_grad()
    def update(self, model, *, decay: float) -> None:
        source = _unwrap(model)
        state = source.state_dict(keep_vars=True)
        params = dict(source.named_parameters(remove_duplicate=False))
        for n, value in self.param_shard.items():
            if n in self._trainable:
                current = params[n]
                if isinstance(current, DTensor):
                    current = current.to_local()
                value.mul_(decay).add_(current.detach().to(value.device), alpha=1 - decay)
        for n in self._buffer_names:
            self.buffer_shard[n].copy_(state[n].detach().to(self.device))

    def state_dict_shard(self):
        return OrderedDict(list(self.param_shard.items()) + list(self.buffer_shard.items()))

    def _dcp_state_dict(self):
        if not self._fsdp2:
            raise NotImplementedError("DCP EMA state is only supported for FSDP2")
        state = OrderedDict()
        for name, value in self.param_shard.items():
            mesh, placements, shape, stride = self._fsdp2_layout[name]
            state[name] = DTensor.from_local(
                value.to(mesh.device_type),
                mesh,
                placements,
                run_check=False,
                shape=shape,
                stride=stride,
            )
        state.update((name, value.detach()) for name, value in self.buffer_shard.items())
        return state

    @torch.no_grad()
    def _load_dcp_state_dict(self, state) -> None:
        if not self._fsdp2:
            raise NotImplementedError("DCP EMA state is only supported for FSDP2")
        for name, target in self.param_shard.items():
            value = state[name]
            if isinstance(value, DTensor):
                value = value.to_local()
            target.copy_(value.to(target.device))
        for name, target in self.buffer_shard.items():
            target.copy_(state[name].to(target.device))

    def state_dict(self):
        if self._fsdp2:
            full = OrderedDict()
            for name, value in self.param_shard.items():
                mesh, placements, shape, stride = self._fsdp2_layout[name]
                distributed = DTensor.from_local(
                    value.to(mesh.device_type), mesh, placements, run_check=False, shape=shape, stride=stride
                )
                full[name] = distributed.full_tensor().detach().cpu()
            if self.rank == 0:
                full.update((name, value.detach().cpu()) for name, value in self.buffer_shard.items())
                return OrderedDict((name, full[name]) for name in sorted(full))
            return None
        local = {k: v.detach().cpu() for k, v in self.state_dict_shard().items()}
        if self.world_size == 1:
            return OrderedDict((n, local[n]) for n in sorted(local))
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, local, group=self.group)
        if self.rank != 0:
            return None
        out = {}
        [out.update(part) for part in gathered]
        return OrderedDict((n, out[n]) for n in sorted(out))

    def load_state_dict(self, state):
        if self.world_size > 1:
            payload = [state if self.rank == 0 else None]
            dist.broadcast_object_list(payload, src=0, group=self.group)
            state = payload[0]
        if state is None:
            raise ValueError("root rank must provide EMA state")
        if self._fsdp2:
            for name, target in self.param_shard.items():
                mesh, placements, shape, stride = self._fsdp2_layout[name]
                full = state[name].to(mesh.device_type)
                replicated = DTensor.from_local(
                    full, mesh, [Replicate() for _ in range(mesh.ndim)], run_check=False, shape=shape, stride=stride
                )
                target.copy_(replicated.redistribute(mesh, placements).to_local().to(target.device))
            for name, target in self.buffer_shard.items():
                target.copy_(state[name].to(target.device))
            return
        for n, target in self.state_dict_shard().items():
            target.copy_(state[n].to(target.device))
