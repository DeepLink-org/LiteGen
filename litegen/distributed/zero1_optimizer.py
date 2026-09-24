"""ZeroRedundancyOptimizer adapters used by LiteGen ZeRO-1."""

import copy
import time

import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer

from ..utils.profiling import (
    profile_steps_enabled,
    sync_phase_count,
    sync_phase_end,
    sync_phase_report,
    sync_phase_start,
    trace_sync_enabled,
)

__all__ = ["LiteGenZeroRedundancyOptimizer", "MasterWeightZeroRedundancyOptimizer"]


class LiteGenZeroRedundancyOptimizer(ZeroRedundancyOptimizer):
    """Zero1 optimizer with bounded bucket parameter synchronization."""

    def __init__(self, *args, **kwargs):
        self._litegen_bucket_sync = bool(kwargs.pop("litegen_bucket_sync", True))
        self._litegen_bucket_size_mb = int(kwargs.pop("litegen_bucket_size_mb", 64))
        if self._litegen_bucket_sync and bool(kwargs.get("parameters_as_bucket_view", False)):
            raise ValueError(
                "litegen_bucket_sync=True is incompatible with "
                "parameters_as_bucket_view=True; choose one parameter "
                "synchronization implementation"
            )
        self._sync_buffers = {}
        super().__init__(*args, **kwargs)

    def step(self, closure=None, **kwargs):
        engine = getattr(self, "_litegen_zero1_engine", None)
        if engine is not None and not engine._backward_finalized:
            engine.finalize_backward()
        try:
            return super().step(closure=closure, **kwargs)
        finally:
            self._litegen_end_grad_cycle()

    def zero_grad(self, set_to_none: bool = True):
        self._litegen_end_grad_cycle()
        return super().zero_grad(set_to_none=set_to_none)

    def _litegen_end_grad_cycle(self):
        """Mark the reduced gradients as consumed so the next backward reduces again.

        ``set_overlap_armed()`` is the engine's per-step entry point, but a
        plain training loop never calls it.  Without this reset the engine
        stays finalized after the first step: ``finalize_backward()`` is then
        skipped and ``clip_grad_norm()`` measures the FP32 flat buffers that
        the master optimizer already released, silently reporting a zero norm
        and leaving later steps unclipped.
        """

        engine = getattr(self, "_litegen_zero1_engine", None)
        if engine is not None:
            engine._backward_finalized = False

    def _litegen_rank_params(self, partitioned):
        """Model parameters per rank, with FP32 master shadows translated back.

        ``_partition_parameters()`` returns the very group dicts that were handed
        to the local optimizer, and ``MasterParamAdamW`` rewrites ``group["params"]``
        on them in place.  The cache is therefore asymmetric: this rank's slot
        holds FP32 masters while every peer slot still holds BF16 model
        parameters.  Synchronizing that directly all-gathers a dtype no peer
        owns and publishes an all-zero buffer over every peer-owned weight, so
        the shadows have to be mapped back exactly as the ZeRO-1 engine does
        when it builds its owner map.
        """

        master_to_model = dict(getattr(self.optim, "_model_for_master", None) or {})
        master_to_model.update(getattr(self, "_litegen_model_for_master", None) or {})
        if not master_to_model:
            return [
                [p for group in partitioned[rank] for p in group.get("params", ())] for rank in range(self.world_size)
            ]
        return [
            [master_to_model.get(id(p), p) for group in partitioned[rank] for p in group.get("params", ())]
            for rank in range(self.world_size)
        ]

    def _sync_params(self):
        if not self._litegen_bucket_sync:
            return super()._sync_params()
        sync_phase_start("partition")
        partitioned = self._partition_parameters()
        rank_params = self._litegen_rank_params(partitioned)
        dtypes = {p.dtype for params in rank_params for p in params}
        sync_phase_end("partition")
        # NCCL collectives cannot mix dtypes. Synchronize each dtype in a
        # deterministic order; this keeps the fast all-gather path even when a
        # model has a small FP32 parameter group alongside BF16 weights.
        for dtype in sorted(dtypes, key=str):
            dtype_params = [[p for p in params if p.dtype == dtype] for params in rank_params]
            self._sync_params_dtype(dtype_params, dtype)
        sync_phase_report()

    def _sync_params_dtype(self, rank_params, dtype):
        """All-gather one parameter dtype in bounded chunks."""

        local_rank = dist.get_rank(group=self.process_group)
        first_param = next((p for params in rank_params for p in params), None)
        if first_param is None:
            return None
        sync_phase_start("setup")
        device = first_param.device
        capacity = max(
            self._litegen_bucket_size_mb * 1024 * 1024 // max(first_param.element_size(), 1),
            1,
        )
        local_sizes = torch.tensor(
            [sum(p.numel() for p in params) for params in rank_params],
            device=device,
            dtype=torch.int64,
        )
        # Every rank computes the same number of chunks, even when partition
        # sizes differ by a few tensors.
        max_size = int(local_sizes.max().item())
        num_chunks = (max_size + capacity - 1) // capacity
        send = torch.empty(capacity, device=device, dtype=dtype)
        recv = [torch.empty_like(send) for _ in range(self.world_size)]
        trace_sync = trace_sync_enabled()
        if trace_sync:
            print(
                f"[LiteGen Zero1 sync] all_gather chunks={num_chunks} "
                f"capacity={capacity} dtype={dtype} max_numel={max_size}",
                flush=True,
            )
        # Materialize non-contiguous tensors at most once per synchronization.
        # Calling reshape() inside every chunk would repeatedly allocate a full
        # temporary for layouts such as [1, 32, 3072], dominating the sync.
        flat_rank_params = []
        noncontiguous = []
        for params in rank_params:
            flats, copies = [], []
            for parameter in params:
                if parameter.data.is_contiguous():
                    flats.append(parameter.data.view(-1))
                    copies.append(False)
                else:
                    flats.append(parameter.data.reshape(-1))
                    copies.append(True)
            flat_rank_params.append(flats)
            noncontiguous.append(copies)
        sync_phase_count("noncontig", sum(sum(c) for c in noncontiguous))
        sync_phase_count("chunks", num_chunks)
        sync_phase_end("setup")

        def _copy_to_chunk(params, start, target):
            target.zero_()
            cursor = 0
            target_end = start + target.numel()
            for parameter in params:
                end = cursor + parameter.numel()
                lo, hi = max(start, cursor), min(target_end, end)
                if lo < hi:
                    src = parameter[lo - cursor : hi - cursor]
                    target[lo - start : hi - start].copy_(src)
                cursor = end
                if cursor >= target_end:
                    break

        def _copy_from_chunk(params, start, source):
            cursor = 0
            source_end = start + source.numel()
            for parameter in params:
                end = cursor + parameter.numel()
                lo, hi = max(start, cursor), min(source_end, end)
                if lo < hi:
                    dst = parameter[lo - cursor : hi - cursor]
                    dst.copy_(source[lo - start : hi - start])
                cursor = end
                if cursor >= source_end:
                    break

        for chunk_idx in range(num_chunks):
            start = chunk_idx * capacity
            sync_phase_start("pack")
            _copy_to_chunk(flat_rank_params[local_rank], start, send)
            sync_phase_end("pack")
            sync_phase_start("comm")
            dist.all_gather(recv, send, group=self.process_group)
            sync_phase_end("comm")
            sync_phase_start("unpack")
            for source_rank, source_params in enumerate(flat_rank_params):
                if source_rank != local_rank:
                    _copy_from_chunk(source_params, start, recv[source_rank])
            sync_phase_end("unpack")
        # Non-contiguous parameters use a one-time flattened staging tensor;
        # write those views back to the real model tensors after all chunks.
        sync_phase_start("writeback")
        for rank, params in enumerate(rank_params):
            if rank == local_rank:
                continue
            for parameter, flat, was_copied in zip(params, flat_rank_params[rank], noncontiguous[rank]):
                if was_copied:
                    parameter.data.copy_(flat.view_as(parameter))
        sync_phase_end("writeback")

    def _sync_params_broadcast(self, rank_params=None):
        """Safe per-bucket fallback for mixed parameter dtypes."""
        if rank_params is None:
            partitioned = self._partition_parameters()
            rank_params = self._litegen_rank_params(partitioned)
        capacity_bytes = max(self._litegen_bucket_size_mb, 1) * 1024 * 1024
        for rank, params in enumerate(rank_params):
            cursor = 0
            while cursor < len(params):
                first = params[cursor]
                capacity = max(capacity_bytes // max(first.element_size(), 1), first.numel())
                key = (first.device, first.dtype, capacity)
                buffer = self._sync_buffers.get(key)
                if buffer is None:
                    buffer = torch.empty(capacity, device=first.device, dtype=first.dtype)
                    self._sync_buffers[key] = buffer
                bucket_params, bucket_numel = [], 0
                while cursor < len(params):
                    parameter = params[cursor]
                    if bucket_params and bucket_numel + parameter.numel() > capacity:
                        break
                    bucket_params.append(parameter)
                    bucket_numel += parameter.numel()
                    cursor += 1
                view = buffer[:bucket_numel]
                is_source = dist.get_rank(group=self.process_group) == rank
                if is_source:
                    offset = 0
                    for parameter in bucket_params:
                        count = parameter.numel()
                        view[offset : offset + count].copy_(parameter.data.reshape(-1))
                        offset += count
                global_rank = dist.distributed_c10d.get_global_rank(self.process_group, rank)
                dist.broadcast(view, src=global_rank, group=self.process_group)
                if not is_source:
                    offset = 0
                    for parameter in bucket_params:
                        count = parameter.numel()
                        parameter.data.copy_(view[offset : offset + count].view_as(parameter))
                        offset += count


class MasterWeightZeroRedundancyOptimizer(LiteGenZeroRedundancyOptimizer):
    """Zero1 wrapper that also clears gradients on detached master shadows."""

    def step(self, closure=None, **kwargs):
        engine = getattr(self, "_litegen_zero1_engine", None)
        if engine is not None and not engine._backward_finalized:
            engine.finalize_backward()
        profile = profile_steps_enabled()
        if not profile:
            return super().step(closure=closure, **kwargs)
        if self._overlap_with_ddp:
            return super().step(closure=closure, **kwargs)
        # The profiling path drives the local step and parameter sync directly,
        # so it has to end the gradient cycle itself.
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            print("[LiteGen Zero1 trace] local_optimizer_begin", flush=True)
            loss = self._local_step(closure=closure, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            print("[LiteGen Zero1 trace] local_optimizer_done", flush=True)
            print("[LiteGen Zero1 trace] parameter_sync_begin", flush=True)
            self._sync_params()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            print("[LiteGen Zero1 trace] parameter_sync_done", flush=True)
        finally:
            self._litegen_end_grad_cycle()
        self.last_step_timing = {
            "local_optimizer": t1 - t0,
            "parameter_sync": t2 - t1,
            "total": t2 - t0,
        }
        return loss

    def zero_grad(self, set_to_none: bool = True):
        result = super().zero_grad(set_to_none=set_to_none)
        local_optimizer = getattr(self, "optim", None)
        if local_optimizer is not None:
            local_optimizer.zero_grad(set_to_none=set_to_none)
        return result

    def state_dict(self):
        """Consolidate global state even though the local shard holds shadows.

        ``ZeroRedundancyOptimizer.state_dict`` maps every partitioned
        parameter back to a global index through ``_param_to_index``, which is
        built from the exposed model parameters.  ``MasterParamAdamW`` rewrites
        this rank's ``group["params"]`` in place with FP32 master shadows, and
        those were never registered, so the unmodified lookup raises
        ``KeyError`` for exactly the local partition.  Registering each shadow
        under its model parameter's index keeps the saved state in the model's
        global indexing, and the entries are removed again so the rest of ZRO
        continues to see a model-parameter-only mapping.
        """

        master_to_model = dict(getattr(self.optim, "_model_for_master", None) or {})
        master_to_model.update(getattr(self, "_litegen_model_for_master", None) or {})
        if not master_to_model:
            return super().state_dict()

        index_by_model_id = {id(parameter): index for parameter, index in self._param_to_index.items()}
        cache = self._param_to_index_cache
        registered = []
        for group in self._partition_parameters()[self.rank]:
            for parameter in group["params"]:
                if parameter in cache:
                    continue
                model_parameter = master_to_model.get(id(parameter))
                if model_parameter is None:
                    continue
                index = index_by_model_id.get(id(model_parameter))
                if index is None:
                    continue
                cache[parameter] = index
                registered.append(parameter)
        try:
            return super().state_dict()
        finally:
            for parameter in registered:
                cache.pop(parameter, None)

    def load_state_dict(self, state_dict):
        """Restore state through ``MasterParamAdamW``'s flat-buffer materialization.

        Two separate problems stack up here, and fixing only the first is not
        enough. (1) ``ZeroRedundancyOptimizer.load_state_dict`` looks up each
        entry's owner through ``self._index_to_param[index]`` -- always a
        model parameter, since ``_index_to_param`` is built from the
        wrapper's own model-parameter-keyed ``param_groups`` -- against
        ``self._param_to_rank``, which is built from ``_partition_parameters()``
        and inherits the same asymmetry as :meth:`state_dict`: this rank's
        slice was rewritten to hold FP32 master shadows, so the model
        parameters it owns were never registered as keys there, and the very
        first owned entry raises ``KeyError``. (2) even patched, the base
        implementation restores the local shard with a raw
        ``self.optim.state[param] = value`` assignment, which bypasses
        ``MasterParamAdamW.load_state_dict()`` entirely.  The functional flat
        path reads moments from resident flat buffers rather than from the
        per-parameter tensors ``Optimizer.load_state_dict`` installs, so
        those loaded values would be silently overwritten by zero-initialized
        views on the very next ``step()``.

        ``super().load_state_dict()`` is still called, for the group-level
        bookkeeping (learning rate, weight decay, ...) it synchronizes; the
        per-parameter moments it installs into ``self.optim.state`` are dead
        (keyed by model parameters ``MasterParamAdamW`` never reads by) and
        are superseded below by feeding this rank's slice of the *original*
        incoming state through ``self.optim.load_state_dict()`` --
        ``MasterParamAdamW``'s own override, keyed by this rank's local shard
        indices -- which is what actually copies the loaded values into the
        flat buffers.
        """

        master_to_model = dict(getattr(self.optim, "_model_for_master", None) or {})
        master_to_model.update(getattr(self, "_litegen_model_for_master", None) or {})
        if not master_to_model:
            return super().load_state_dict(state_dict)

        # Captured before super() mutates ``state_dict["state"]`` in place
        # (every index this rank does not own is nulled out there).
        index_by_model_id = {id(parameter): index for parameter, index in self._param_to_index.items()}
        owned_state_by_master_id = {}
        for master_shadow, model_parameter in master_to_model.items():
            index = index_by_model_id.get(id(model_parameter))
            value = state_dict["state"].get(index) if index is not None else None
            if value is not None:
                owned_state_by_master_id[id(master_shadow)] = copy.deepcopy(value)

        cache = self._param_to_rank_cache
        registered = []
        for model_parameter in master_to_model.values():
            if model_parameter not in cache:
                cache[model_parameter] = self.rank
                registered.append(model_parameter)
        try:
            result = super().load_state_dict(state_dict)
        finally:
            for model_parameter in registered:
                cache.pop(model_parameter, None)

        if owned_state_by_master_id:
            local_index_by_master_id = {}
            local_groups = []
            next_index = 0
            for group in self.optim.param_groups:
                indices = []
                for master_shadow in group["params"]:
                    local_index_by_master_id[id(master_shadow)] = next_index
                    indices.append(next_index)
                    next_index += 1
                local_group = {key: value for key, value in group.items() if key != "params"}
                local_group["params"] = indices
                local_groups.append(local_group)
            local_state = {
                local_index_by_master_id[master_id]: value
                for master_id, value in owned_state_by_master_id.items()
                if master_id in local_index_by_master_id
            }
            self.optim.load_state_dict({"state": local_state, "param_groups": local_groups})
        return result
