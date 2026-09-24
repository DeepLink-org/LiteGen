"""LiteGen-owned ZeRO-1 gradient reduction without a DDP reducer.

Two execution modes share one bucket layout:

* **overlapped** (automatic after one serial learning step on the FP32 master
  path, with an explicit override for variable schedules) -- a
  post-accumulate-grad hook packs
  each gradient into its bucket and releases ``parameter.grad`` immediately, so
  autograd storage is freed *during* backward instead of piling up until the end.
  A bucket whose entries have all arrived is reduce-scattered on a side stream
  while backward keeps running.  This is DeepSpeed's ``contiguous_gradients`` +
  ``overlap_comm`` pair, reducing exposed communication and live gradient memory.
* **serial** -- the original single-pass loop, kept for the BF16-native path
  (which writes reduced values back into ``parameter.grad`` rather than into an
  optimizer-owned FP32 flat) and as the fallback when backward ran unarmed.

Buckets are always *issued* in index order, so every rank runs the identical
collective sequence even when ``find_unused_parameters`` leaves some buckets
short.  Offsets are assigned in reverse parameter order so that bucket 0 holds
the last layers -- the gradients backward produces first -- which is what lets
the ready prefix advance without stalling.
"""

import contextlib
import time
import warnings
import weakref
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_leaves

from ..utils.profiling import profile_steps_enabled
from .zero1_clip import register_zero1_parameters

# PyTorch 2.13 renamed ``reduce_scatter_tensor`` to ``reduce_scatter_single`` and
# deprecated the old spelling; both take the same arguments.  ``collective.py``
# applies the same fallback to ``all_gather_into_tensor``.  Code patching this
# collective must patch this module attribute, not the ``torch.distributed`` one.
if hasattr(dist, "reduce_scatter_single"):
    _reduce_scatter = dist.reduce_scatter_single
else:
    _reduce_scatter = dist.reduce_scatter_tensor


@dataclass(frozen=True)
class _GradientEntry:
    parameter: torch.nn.Parameter
    owner: int
    offset: int
    numel: int


@dataclass
class _DTypeLayout:
    dtype: torch.dtype
    entries: list[_GradientEntry]
    rank_sizes: list[int]


@dataclass
class _Bucket:
    dtype: torch.dtype
    device: torch.device
    start: int
    size: int
    overlaps: list[tuple[_GradientEntry, int, int]]
    index: int = 0
    pending: int = 0


class _StagingPool:
    """Round-robin packed buffers plus one reduce-scatter output.

    ``depth`` buffers let the compute stream fill bucket i+1 while the side
    stream is still reducing bucket i (DeepSpeed's ``bucket.index = 1 - index``).
    One ``reduced`` buffer suffices because the side stream is serial: bucket
    i+1's reduce-scatter is queued behind bucket i's unpack on the same stream.
    """

    def __init__(self, dtype, device, capacity, world_size, depth):
        self.buffers = [torch.empty(world_size * capacity, dtype=dtype, device=device) for _ in range(depth)]
        self.events = [None] * depth
        self.reduced = torch.empty(capacity, dtype=dtype, device=device)
        self.cursor = 0

    def acquire(self, use_cuda):
        index = self.cursor
        self.cursor = (self.cursor + 1) % len(self.buffers)
        event = self.events[index]
        if event is not None:
            if use_cuda:
                # Only stalls if backward outran the reduction by ``depth``
                # buckets, which at ~4 ms per bucket against ~100 ms of compute
                # does not happen in practice.
                torch.cuda.current_stream().wait_event(event)
            self.events[index] = None
        return index


class LiteGenZero1Engine:
    """Pack owner partitions and reduce-scatter one bounded bucket at a time.

    ``overlap_comm`` learns the number of backward calls in the first optimizer
    step and automatically arms the final backward of subsequent stable steps.
    ``release_grad_buffer`` releases the model-dtype gradient partition after
    the FP32 cast. Set it to False to reuse that storage across overlapped steps.
    Both options are supplied by ``Zero1Config`` when using the LiteGen runtime.
    """

    def __init__(
        self,
        model,
        *,
        bucket_size_mb=128,
        staging_depth=2,
        overlap_comm=True,
        release_grad_buffer=True,
    ):
        self.model = model
        self.bucket_size_mb = max(int(bucket_size_mb), 1)
        self.staging_depth = max(int(staging_depth), 1)
        self.overlap_comm = bool(overlap_comm)
        # Release the partition after the FP32 cast, then allocate lazily at
        # the first bucket issue. Keeping it resident avoids allocation churn
        # but adds a gradient partition to the next forward's live memory.
        self._release_owned_flat = bool(release_grad_buffer)
        self.process_group = None
        self.world_size = 1
        self.rank = 0
        self._owner_by_model_id = {}
        self._layouts: list[_DTypeLayout] = []
        self._buckets: list[_Bucket] = []
        self._entry_buckets: dict[int, list[tuple[_Bucket, int, int]]] = {}
        self._owned_flat = {}
        self._managed_model_ids = set()
        self._staging = {}
        self._pools = {}
        self._hook_handles = []
        self._backward_root_tasks = set()
        self._observed_output_tensors = weakref.WeakValueDictionary()
        self._overlap_error = None
        self._unreduced_grad_versions = {}
        self._manual_overlap_control = False
        self._expected_backwards = None
        self._backwards_this_step = 0
        self._buffer_hook_handle = None
        self._flat_optimizer = None
        self._overlap_enabled = False
        self._side_stream = None
        self._armed = False
        self._next_bucket = 0
        self._flat_targets = {}
        self._ready_model_ids = set()
        self._arrived = set()
        self._never_grad = frozenset()
        self._backward_finalized = False
        self._bucket_count = 0
        self._input_bytes = 0
        self._epilogue_start = 0
        self.last_timing = None

    def broadcast_parameters(self):
        """Publish rank 0's initial parameters and buffers to every rank.

        Mirrors the one-time state sync ``DistributedDataParallel`` performs
        at construction (``sync_module_states``), so a model that happens to
        carry buffers (for example BatchNorm running stats) starts identical
        on every rank.  Ongoing per-forward buffer sync is installed
        separately in :meth:`bind_optimizer`, once the ZeRO-1 process group is
        known.
        """

        if dist.is_initialized() and dist.get_world_size() > 1:
            for parameter in self.model.parameters():
                dist.broadcast(parameter.data, src=0)
            for buffer in self.model.buffers():
                dist.broadcast(buffer.data, src=0)

    @staticmethod
    def validate_process_group(process_group):
        """Reject unsupported subgroups using membership, not object identity.

        Initial model publication uses WORLD and subsequent buffer broadcasts
        use global rank zero. A separately created group containing every WORLD
        rank has the same supported topology; a proper subgroup does not.
        This check only reads local process-group metadata, before collectives.
        """

        world_size = dist.get_world_size()
        group_size = dist.get_world_size(group=process_group)
        message = (
            "LiteGen ZeRO-1 supports pure data parallelism only: the optimizer "
            "data-parallel group must contain every WORLD rank; subgroup/hybrid "
            "training is not supported"
        )
        if group_size != world_size:
            raise ValueError(f"{message} (group_size={group_size}, world_size={world_size})")
        get_ranks = getattr(dist, "get_process_group_ranks", None)
        if not callable(get_ranks):
            raise RuntimeError(
                "LiteGen ZeRO-1 requires torch.distributed.get_process_group_ranks "
                "to validate its WORLD membership before model synchronization"
            )
        ranks = get_ranks(process_group)
        if len(ranks) != world_size or set(ranks) != set(range(world_size)):
            raise ValueError(f"{message} (group_ranks={ranks}, world_size={world_size})")

    def bind_optimizer(self, optimizer):
        self.validate_process_group(optimizer.process_group)
        optimizer._partition_parameters()
        self.process_group = optimizer.process_group
        self.world_size = dist.get_world_size(group=self.process_group)
        self.rank = dist.get_rank(group=self.process_group)
        self._flat_optimizer = getattr(optimizer, "optim", optimizer)
        optimizer._litegen_zero1_engine = self
        self._flat_optimizer._litegen_zero1_engine = self
        # ``_param_to_rank`` spans the whole model on every rank, but it is not
        # uniformly keyed: ``MasterParamAdamW`` rewrites ``group["params"]`` in
        # place on the group dicts ZRO shares with its local optimizer, so the
        # entries this rank owns are keyed by FP32 master shadows while the
        # peer-owned entries stay keyed by model parameters.  Translating the
        # shadows back is what makes the owner map identical on every rank; a
        # raw ``id()`` lookup silently drops exactly the local partition, and
        # ranks then build divergent bucket layouts and reduce-scatter
        # mismatched sizes.
        model_for_master = dict(getattr(self._flat_optimizer, "_model_for_master", None) or {})
        model_for_master.update(getattr(optimizer, "_litegen_model_for_master", None) or {})
        self._owner_by_model_id = {
            id(model_for_master.get(id(parameter), parameter)): int(owner)
            for parameter, owner in optimizer._param_to_rank.items()
        }
        self._build_layout()
        register_zero1_parameters(self.model.parameters(), self)

        # Overlap needs somewhere to put reduced values that is not
        # ``parameter.grad``, because the hook releases that storage as soon as
        # it is packed.  Only the FP32 master path provides one.
        uses_flat_grad = hasattr(self._flat_optimizer, "zero1_flat_grad_target")
        self._overlap_enabled = uses_flat_grad and self.world_size > 1 and self.overlap_comm
        if self.overlap_comm and not self._overlap_enabled:
            reasons = []
            if not uses_flat_grad:
                reasons.append("the selected optimizer has no FP32 flat-gradient target")
            if self.world_size <= 1:
                reasons.append("the data-parallel world size is not greater than one")
            self._warn(
                "optimization.parallel.zero1.overlap_comm=true was requested, but "
                f"{' and '.join(reasons) or 'its runtime prerequisites are unavailable'}; "
                "ZeRO-1 will use serial reduce-scatter and release_grad_buffer is "
                "inactive. Enable optimizer.fp32_master_weights with bf16/fp16 parameters, "
                "or set overlap_comm=false explicitly."
            )
        elif not self.overlap_comm:
            self._warn(
                "optimization.parallel.zero1.release_grad_buffer="
                f"{str(self._release_owned_flat).lower()} has no effect because "
                "overlap_comm=false selects serial reduce-scatter."
            )
        self._side_stream = None
        if self._overlap_enabled and any(
            entry.parameter.is_cuda for layout in self._layouts for entry in layout.entries
        ):
            # The hook path itself is device-agnostic; only the side stream (and
            # the record_stream bookkeeping it implies) needs CUDA.  Gloo/CPU
            # runs therefore still exercise packing, prefix flushing and grad
            # release, just synchronously.
            self._side_stream = torch.cuda.Stream()
        self._install_hooks()
        self._install_buffer_broadcast_hook()

    def _warn(self, message):
        if self.rank == 0:
            warnings.warn(f"LiteGen ZeRO-1: {message}", RuntimeWarning, stacklevel=3)

    def _install_buffer_broadcast_hook(self):
        """Re-sync buffers before every forward, matching DDP's default.

        ``DistributedDataParallel`` broadcasts buffers from rank 0 before each
        forward pass (``broadcast_buffers=True`` by default) so a module that
        updates a buffer in place during forward -- BatchNorm's running
        stats are the standard example -- does not drift across ranks.  This
        engine replaces DDP entirely, so nothing else performs that sync.
        Models without buffers (the common case for this codebase's
        LayerNorm/RMSNorm-based transformers) pay nothing: the hook is not
        installed at all.
        """

        if self._buffer_hook_handle is not None:
            self._buffer_hook_handle.remove()
            self._buffer_hook_handle = None
        if not dist.is_initialized() or self.world_size <= 1:
            return
        if next(self.model.buffers(), None) is None:
            return

        def _broadcast_buffers(module, _args):
            for buffer in module.buffers():
                dist.broadcast(buffer.data, src=0, group=self.process_group)

        self._buffer_hook_handle = self.model.register_forward_pre_hook(_broadcast_buffers)

    # ------------------------------------------------------------------ layout

    def _build_layout(self):
        entries_by_dtype = {}
        sizes_by_dtype = {}
        self._managed_model_ids = set(self._owner_by_model_id)
        # Reverse order so bucket 0 covers the parameters backward reaches
        # first.  Offsets are private to this engine -- writeback indexes each
        # parameter relative to its own ``entry.offset`` -- so the choice only
        # affects how early buckets complete, not what lands where.
        for parameter in reversed(list(self.model.parameters())):
            if not parameter.requires_grad:
                continue
            owner = self._owner_by_model_id.get(id(parameter))
            if owner is None:
                continue
            entries = entries_by_dtype.setdefault(parameter.dtype, [])
            sizes = sizes_by_dtype.setdefault(parameter.dtype, [0] * self.world_size)
            offset = sizes[owner]
            count = parameter.numel()
            entries.append(_GradientEntry(parameter, owner, offset, count))
            sizes[owner] += count
        self._layouts = []
        self._buckets = []
        self._entry_buckets = {}
        for dtype in sorted(entries_by_dtype, key=str):
            entries = entries_by_dtype[dtype]
            rank_sizes = sizes_by_dtype[dtype]
            capacity = self._bucket_capacity(dtype)
            device = entries[0].parameter.device
            for bucket_start in range(0, max(rank_sizes, default=0), capacity):
                bucket_size = min(capacity, max(rank_sizes) - bucket_start)
                overlaps = []
                for entry in entries:
                    lo = max(entry.offset, bucket_start)
                    hi = min(entry.offset + entry.numel, bucket_start + bucket_size)
                    if lo < hi:
                        overlaps.append((entry, lo, hi))
                bucket = _Bucket(dtype, device, bucket_start, bucket_size, overlaps, len(self._buckets))
                self._buckets.append(bucket)
                for entry, lo, hi in overlaps:
                    self._entry_buckets.setdefault(id(entry.parameter), []).append((bucket, lo, hi))
            self._layouts.append(_DTypeLayout(dtype, entries, rank_sizes))
        self._owned_flat = {}

    def _bucket_capacity(self, dtype):
        element_size = torch.empty((), dtype=dtype).element_size()
        return max(self.bucket_size_mb * 1024 * 1024 // element_size, 1)

    def _pool(self, bucket):
        capacity = self._bucket_capacity(bucket.dtype)
        key = (bucket.dtype, bucket.device, capacity)
        pool = self._pools.get(key)
        if pool is None:
            pool = _StagingPool(bucket.dtype, bucket.device, capacity, self.world_size, self.staging_depth)
            self._pools[key] = pool
        return pool

    # ------------------------------------------------------------- overlap path

    def _install_hooks(self):
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []
        parameters = tuple(entry.parameter for layout in self._layouts for entry in layout.entries)
        if self._overlap_enabled:
            if not callable(getattr(torch._C, "_current_graph_task_id", None)) or not callable(
                getattr(torch.autograd.Variable._execution_engine, "queue_callback", None)
            ):
                raise RuntimeError(
                    "LiteGen ZeRO-1 overlap requires PyTorch autograd graph-task "
                    "tracking; this build does not provide it. Set "
                    "optimization.parallel.zero1.overlap_comm=false."
                )
            self._hook_handles.append(self.model.register_forward_hook(self._observe_forward_outputs))
            self._hook_handles.append(
                torch.autograd.graph.register_multi_grad_hook(parameters, self._on_backward_start, mode="any")
            )
        for layout in self._layouts:
            for entry in layout.entries:
                self._hook_handles.append(entry.parameter.register_post_accumulate_grad_hook(self._make_hook(entry)))

    def _observe_forward_outputs(self, _module, _inputs, output):
        """Observe the outer backward before checkpoint recomputation begins.

        Parameter hooks also run inside reentrant autograd tasks. Counting
        those as separate backwards would teach automatic overlap a fictitious
        accumulation window. Output hooks identify the outer task without
        traversing the autograd graph or changing the module's return value.
        Recomputed forwards must not label their nested tasks as outer tasks.
        """

        if not self._overlap_enabled or torch._C._current_graph_task_id() != -1:
            return
        seen = set()
        for tensor in tree_leaves(output):
            if (
                isinstance(tensor, torch.Tensor)
                and tensor.requires_grad
                and tensor.grad_fn is not None
                and id(tensor) not in seen
                and id(tensor) not in self._observed_output_tensors
            ):
                seen.add(id(tensor))
                tensor.register_hook(self._observe_backward_root)
                self._observed_output_tensors[id(tensor)] = tensor

    def _observe_backward_root(self, _gradient):
        task = torch._C._current_graph_task_id()
        if task not in self._backward_root_tasks:
            self._backward_root_tasks.add(task)
            torch.autograd.Variable._execution_engine.queue_callback(lambda: self._backward_root_tasks.discard(task))

    def _fail_overlap(self, reason):
        # A previously issued bucket cannot be safely replayed. Keep the error
        # latched so catching backward's exception cannot make step() consume a
        # partial reduction. A fresh engine is required after this failure.
        self._overlap_error = (
            f"LiteGen ZeRO-1: {reason}. Reentrant checkpointing or repeated "
            "gradient accumulation for one parameter within a backward is not "
            "supported by overlap; restart with "
            "optimization.parallel.zero1.overlap_comm=false, or use "
            "checkpoint(..., use_reentrant=False)."
        )
        raise RuntimeError(self._overlap_error)

    def _make_hook(self, entry):
        def hook(parameter):
            # Gradient arrival is the authoritative start of a new reduction
            # cycle. Reset here as well as in the optimizer adapter so direct
            # model.zero_grad()/backward() loops cannot leave finalize_backward
            # incorrectly short-circuited by the previous cycle's state.
            self._backward_finalized = False
            if self._armed:
                self._on_grad_ready(entry)
            elif parameter.grad is not None:
                self._unreduced_grad_versions[id(parameter)] = (id(parameter.grad), parameter.grad._version)

        return hook

    def _validate_unreduced_gradients(self):
        """Reject local-gradient mutation before the global reduction."""

        for parameter in self.model.parameters():
            snapshot = self._unreduced_grad_versions.get(id(parameter))
            if snapshot is None or parameter.grad is None:
                continue
            if snapshot != (id(parameter.grad), parameter.grad._version):
                raise RuntimeError(
                    "a LiteGen ZeRO-1 gradient was modified after backward but before "
                    "reduce-scatter. This usually means a previously imported "
                    "torch.nn.utils.clip_grad_norm_ alias bypassed LiteGen dispatch; "
                    "use torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm) "
                    "or gen.clip_grad_norm_(model.parameters(), max_norm)"
                )

    def _on_backward_start(self, _gradient):
        """Arm the learned final backward without training-loop cooperation."""

        if self._overlap_error is not None:
            raise RuntimeError(self._overlap_error)
        self._backward_finalized = False
        if not self._overlap_enabled:
            return
        task = torch._C._current_graph_task_id()
        if self._backward_root_tasks and task not in self._backward_root_tasks:
            self._fail_overlap("a nested/reentrant backward reached a parameter gradient hook")
        if not self._backward_root_tasks:
            if self._armed and (self._arrived or self._next_bucket):
                self._fail_overlap("the outer backward boundary was lost after overlap recorded gradients")
            # A direct model.forward() call, opaque output container, or an
            # entire model wrapped in a reentrant checkpoint can hide the outer
            # task. No parameter has been packed yet at this callback, so it is
            # safe to retain its gradients and use serial reduction thereafter.
            self._warn(
                "the outer model backward boundary could not be observed; "
                "overlap_comm is disabled and serial reduce-scatter will be "
                "used. Call the prepared model normally and return tensors in "
                "a supported pytree container to enable automatic overlap."
            )
            self._overlap_enabled = False
            self._armed = False
            self._expected_backwards = None
            return
        self._backwards_this_step += 1
        if self._manual_overlap_control or self._expected_backwards is None:
            return
        if self._backwards_this_step == self._expected_backwards:
            self._prepare_step()
            self._armed = True
            return
        if self._backwards_this_step > self._expected_backwards:
            raise RuntimeError(
                "LiteGen ZeRO-1 automatic overlap observed more backward calls than "
                f"the learned accumulation window ({self._expected_backwards}). The "
                "accumulation schedule changed after gradients were reduced; use "
                "engine.set_overlap_armed(is_last_micro_batch) for a variable schedule"
            )

    def set_overlap_armed(self, armed: bool):
        """Override automatic learning for a variable accumulation schedule.

        Gradient accumulation micro-batches must run unarmed: the hooks would
        otherwise consume and release each micro-batch's contribution instead of
        letting it accumulate into ``parameter.grad``. Once called, this engine
        remains under explicit control for the rest of its lifetime.
        """

        if self._overlap_error is not None:
            raise RuntimeError(self._overlap_error)
        self._manual_overlap_control = True
        armed = bool(armed) and self._overlap_enabled and dist.is_initialized()
        self._backward_finalized = False
        if armed:
            self._prepare_step()
        self._armed = armed

    @torch.no_grad()
    def _prepare_step(self):
        # Stage reduced gradients in the model dtype. Defer the larger FP32
        # optimizer buffers until backward finishes, when activations are gone.
        for layout in self._layouts:
            owned = layout.rank_sizes[self.rank]
            if not owned or layout.dtype in self._owned_flat:
                continue
            if self._release_owned_flat:
                # Deferred to _issue_bucket(); allocating here would put it back
                # across the forward peak, which is the whole point.
                continue
            device = layout.entries[0].parameter.device
            self._owned_flat[layout.dtype] = torch.zeros(owned, dtype=layout.dtype, device=device)
        # Parameters that produced no gradient last step are not counted, so a
        # bucket containing one is not held hostage by a hook that will never
        # fire.  Without this a single unused parameter stalls its own bucket
        # and every bucket behind it, pushing their reduction into the epilogue. The
        # set is empty on the first armed step and self-corrects thereafter;
        # _on_grad_ready raises if the guess is ever wrong.
        for bucket in self._buckets:
            bucket.pending = sum(
                1 for entry, _lo, _hi in bucket.overlaps if id(entry.parameter) not in self._never_grad
            )
        self._next_bucket = 0
        self._epilogue_start = 0
        self._arrived = set()
        self._ready_model_ids = set()
        self._bucket_count = 0
        self._input_bytes = 0
        for buffer in self._owned_flat.values():
            # Peers may own every element of a bucket, so a slice can go
            # unwritten this step; stale values from the previous step must not
            # survive into the cast.
            buffer.zero_()
            if self._side_stream is not None:
                # Allocated on the compute stream but written by _unpack() on
                # the side stream, so the allocator has to know both.
                buffer.record_stream(self._side_stream)

    @torch.no_grad()
    def _on_grad_ready(self, entry):
        key = id(entry.parameter)
        if key in self._arrived:
            self._fail_overlap("a parameter gradient hook fired more than once in the armed backward")
        self._arrived.add(key)
        if key in self._never_grad:
            # This parameter was excluded from the pending counts on the
            # strength of last step's observation, so its buckets may already
            # have been reduced without it.  Silently dropping the gradient
            # would be a slow, invisible divergence; refuse instead.
            for bucket, _lo, _hi in self._entry_buckets.get(key, ()):
                if bucket.index < self._next_bucket:
                    raise RuntimeError(
                        "LiteGen ZeRO-1: parameter produced a gradient after its "
                        "bucket was reduced.  The set of unused parameters changed "
                        "between steps, which the overlapped reducer does not "
                        "support; set optimization.parallel.zero1.overlap_comm=false "
                        "(or construct the engine with overlap_comm=False) for dynamic graphs."
                    )
            # It arrived in time, so it will be packed at issue; it was never
            # counted, so do not decrement (that would go negative and stall).
            self._flush_ready()
            return
        for bucket, _lo, _hi in self._entry_buckets.get(key, ()):
            bucket.pending -= 1
        self._flush_ready()

    def _flush_ready(self):
        while self._next_bucket < len(self._buckets) and self._buckets[self._next_bucket].pending == 0:
            self._issue_bucket(self._buckets[self._next_bucket])
            self._next_bucket += 1

    @torch.no_grad()
    def _ensure_owned_flat(self, dtype):
        """Allocate this rank's gradient partition on first use this step.

        With ``release_grad_buffer=True``, allocate only when a bucket is
        issued during backward, after activations can start being released.
        Release the partition after casting to FP32 so it does not remain live
        across the next forward. With ``release_grad_buffer=False``, retain it
        between steps to avoid allocation churn at the cost of live memory.
        """

        if dtype in self._owned_flat:
            return
        for layout in self._layouts:
            if layout.dtype is not dtype:
                continue
            owned = layout.rank_sizes[self.rank]
            if not owned:
                return
            buffer = torch.zeros(owned, dtype=dtype, device=layout.entries[0].parameter.device)
            if self._side_stream is not None:
                # Allocated on the compute stream, written by _unpack() on the
                # side stream -- same contract as the resident path.
                buffer.record_stream(self._side_stream)
            self._owned_flat[dtype] = buffer
            return

    @torch.no_grad()
    def _issue_bucket(self, bucket):
        if self._release_owned_flat:
            # Before the side-stream context below, so the allocation happens on
            # the compute stream.
            self._ensure_owned_flat(bucket.dtype)
        # Staging slots are taken here, not when a bucket first receives a
        # gradient.  Gradient arrival does not follow bucket order, so several
        # buckets are partially filled at once; handing each one a slot on first
        # touch lets two live buckets share a buffer and silently overwrite each
        # other.  Acquiring at issue time means slots are consumed strictly in
        # index order, which is exactly what the round-robin depth assumes.
        pool = self._pool(bucket)
        slot = pool.acquire(self._side_stream is not None)
        packed = pool.buffers[slot]
        reduced = pool.reduced
        size = bucket.size
        # Entries whose hook never fired (unused parameters) must contribute
        # zeros rather than whatever the previous bucket left in this slot.
        packed[: self.world_size * size].zero_()
        for entry, lo, hi in bucket.overlaps:
            grad = entry.parameter.grad
            if grad is None:
                continue
            base = entry.owner * size
            packed[base + lo - bucket.start : base + hi - bucket.start].copy_(
                grad.reshape(-1)[lo - entry.offset : hi - entry.offset]
            )
        for entry, _lo, hi in bucket.overlaps:
            # DeepSpeed's contiguous_gradients: once an entry's final bucket has
            # copied it out, drop the autograd allocation while backward is
            # still running instead of retaining all gradients until it ends.
            # An entry's buckets are contiguous and issued in order, so this
            # fires exactly once per parameter.
            if hi >= entry.offset + entry.numel:
                entry.parameter.grad = None
        stream = self._side_stream
        if stream is not None:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
            stream.wait_event(ready)
            context = torch.cuda.stream(stream)
        else:
            context = contextlib.nullcontext()
        with context:
            _reduce_scatter(
                reduced[:size],
                packed[: self.world_size * size],
                op=dist.ReduceOp.SUM,
                group=self.process_group,
            )
            reduced[:size].div_(self.world_size)
            self._unpack(bucket, reduced)
            if stream is not None:
                done = torch.cuda.Event()
                done.record(stream)
                pool.events[slot] = done
        self._bucket_count += 1
        self._input_bytes += self.world_size * size * packed.element_size()

    @torch.no_grad()
    def _unpack(self, bucket, reduced):
        owned_flat = self._owned_flat.get(bucket.dtype)
        if owned_flat is None:
            return
        # Entry offsets and bucket starts are both in owner-partition
        # coordinates, so this rank's share of the bucket is one contiguous
        # run -- no per-entry copies needed.  The tail bucket is sized from
        # max(rank_sizes) and can overhang a smaller partition.
        start = bucket.start
        stop = min(start + bucket.size, owned_flat.numel())
        if start < stop:
            owned_flat[start:stop].copy_(reduced[: stop - start])
        for entry, _lo, _hi in bucket.overlaps:
            # Marked ready even when this rank produced no local gradient for
            # the parameter: peers may have, and their contribution is now in
            # the accumulator.  Leaving it unmarked makes AdamW skip the
            # parameter and silently drop that gradient.
            if entry.owner == self.rank:
                self._ready_model_ids.add(id(entry.parameter))

    @torch.no_grad()
    def _finalize_overlapped(self):
        # Drain every bucket still short of its entries -- unused parameters
        # never fire a hook -- keeping the index order so the collective
        # sequence stays identical across ranks.
        # Anything still unissued was blocked by a bucket whose entries never
        # all arrived (unused parameters).  Because issuing follows the index
        # prefix, one such bucket stalls every bucket behind it, so a large
        # count here means the overlap was defeated -- worth reporting rather
        # than hiding.
        self._epilogue_start = self._next_bucket
        while self._next_bucket < len(self._buckets):
            self._issue_bucket(self._buckets[self._next_bucket])
            self._next_bucket += 1
        if self._side_stream is not None:
            torch.cuda.current_stream().wait_stream(self._side_stream)
        # Activations are released by now, so this is where the serial path
        # allocated the FP32 gradient flat too.
        for layout in self._layouts:
            owned_flat = self._owned_flat.get(layout.dtype)
            if owned_flat is None:
                continue
            for entry in layout.entries:
                if entry.owner != self.rank:
                    continue
                target = self._flat_optimizer.zero1_flat_grad_target(entry.parameter)
                target.copy_(owned_flat[entry.offset : entry.offset + entry.numel])
        self._never_grad = frozenset(self._managed_model_ids - self._arrived)
        for layout in self._layouts:
            for entry in layout.entries:
                entry.parameter.grad = None
        if self._release_owned_flat:
            # The cast into the FP32 flat above is the last read, so the
            # partition buffer can go before the next forward allocates its
            # activations.  Next step re-allocates it in _issue_bucket().
            self._owned_flat.clear()
        self._flat_targets = {}

    # -------------------------------------------------------------- serial path

    @torch.no_grad()
    def _finalize_serial(self):
        uses_flat_grad = hasattr(self._flat_optimizer, "zero1_flat_grad_target")
        for layout in self._layouts:
            native_grad_targets = {}
            capacity = self._bucket_capacity(layout.dtype)
            device = layout.entries[0].parameter.device
            key = (layout.dtype, device, capacity)
            staging = self._staging.get(key)
            if staging is None:
                staging = (
                    torch.empty(self.world_size * capacity, dtype=layout.dtype, device=device),
                    torch.empty(capacity, dtype=layout.dtype, device=device),
                )
                self._staging[key] = staging
            packed, reduced = staging
            for bucket in self._buckets:
                if bucket.dtype is not layout.dtype:
                    continue
                packed[: self.world_size * bucket.size].zero_()
                for entry, lo, hi in bucket.overlaps:
                    if entry.parameter.grad is None:
                        continue
                    start = entry.owner * bucket.size
                    packed[start + lo - bucket.start : start + hi - bucket.start].copy_(
                        entry.parameter.grad.reshape(-1)[lo - entry.offset : hi - entry.offset]
                    )
                _reduce_scatter(
                    reduced[: bucket.size],
                    packed[: self.world_size * bucket.size],
                    op=dist.ReduceOp.SUM,
                    group=self.process_group,
                )
                reduced[: bucket.size].div_(self.world_size)
                for entry, lo, hi in bucket.overlaps:
                    if entry.owner != self.rank:
                        continue
                    # See _unpack(): peers may have contributed even when this
                    # rank produced nothing for the parameter.
                    if uses_flat_grad:
                        target = self._flat_optimizer.zero1_flat_grad_target(entry.parameter)
                        target[lo - entry.offset : hi - entry.offset].copy_(
                            reduced[lo - bucket.start : hi - bucket.start]
                        )
                        self._ready_model_ids.add(id(entry.parameter))
                    else:
                        if entry.parameter.grad is None:
                            entry.parameter.grad = torch.zeros_like(entry.parameter)
                        key = id(entry.parameter)
                        target = native_grad_targets.get(key)
                        if target is None:
                            # reshape can allocate for a strided gradient. Keep
                            # that target across all of this parameter's buckets
                            # and copy it back only after its final slice, so
                            # later buckets still pack the original local grad.
                            target = entry.parameter.grad.reshape(-1)
                            native_grad_targets[key] = target
                        target[lo - entry.offset : hi - entry.offset].copy_(
                            reduced[lo - bucket.start : hi - bucket.start]
                        )
                        if hi == entry.offset + entry.numel:
                            if not entry.parameter.grad.is_contiguous():
                                entry.parameter.grad.copy_(target.view_as(entry.parameter))
                            del native_grad_targets[key]
                self._bucket_count += 1
                self._input_bytes += self.world_size * bucket.size * packed.element_size()
            for entry in layout.entries:
                # On the flat path the reduced gradient now lives in the FP32
                # flat buffer, so the model-side grad is stale for every rank.
                if uses_flat_grad or entry.owner != self.rank:
                    entry.parameter.grad = None

    # ------------------------------------------------------------------ driver

    @torch.no_grad()
    def finalize_backward(self):
        if self._overlap_error is not None:
            raise RuntimeError(self._overlap_error)
        if self._backward_finalized:
            return
        if not dist.is_initialized() or self.world_size <= 1:
            self._backward_finalized = True
            return
        for parameter in self.model.parameters():
            if parameter.requires_grad and id(parameter) not in self._managed_model_ids:
                parameter.grad = None
        profile = profile_steps_enabled()
        sync_cuda = profile and torch.cuda.is_available()
        if sync_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        backwards = self._backwards_this_step
        overlapped = bool(self._armed)
        previous_never_grad = self._never_grad
        if self._armed:
            self._finalize_overlapped()
        else:
            self._validate_unreduced_gradients()
            self._bucket_count = 0
            self._input_bytes = 0
            self._ready_model_ids = set()
            self._finalize_serial()
        if hasattr(self._flat_optimizer, "set_zero1_flat_grad_ready"):
            self._flat_optimizer.set_zero1_flat_grad_ready(self._ready_model_ids)
        if sync_cuda:
            torch.cuda.synchronize()
        self.last_timing = {
            "reduce_scatter": time.perf_counter() - started,
            "buckets": self._bucket_count,
            "input_bytes": self._input_bytes,
            "overlapped": overlapped,
            "overlapped_buckets": self._epilogue_start if overlapped else 0,
        }
        if not self._manual_overlap_control and backwards:
            # The first optimizer step is a serial observation window. Stable
            # training loops then overlap the learned final backward. A shorter
            # window is safe (nothing was reduced yet), so adapt to it.
            if self._expected_backwards is None:
                self._warn(
                    "overlap_comm=true, but the first optimizer step ran serially "
                    f"to learn its accumulation window ({backwards} backward call(s)); "
                    "automatic overlap starts on the next stable step."
                )
                self._expected_backwards = backwards
            elif backwards < self._expected_backwards:
                self._warn(
                    f"the accumulation window shortened from {self._expected_backwards} "
                    f"to {backwards} backward call(s); this step ran serially and the "
                    "automatic overlap boundary was relearned."
                )
                self._expected_backwards = backwards
        if overlapped:
            current_never_grad = self._never_grad
            if current_never_grad != previous_never_grad:
                self._warn(
                    "the set of parameters without gradients changed while overlap "
                    f"was active ({len(previous_never_grad)} -> "
                    f"{len(current_never_grad)}); "
                    f"{self._epilogue_start}/{len(self._buckets)} bucket(s) were issued "
                    "during backward and the remainder ran in the epilogue. A dynamic "
                    "graph should set overlap_comm=false."
                )
            elif self._epilogue_start < len(self._buckets):
                self._warn(
                    f"overlap_comm=true issued only {self._epilogue_start}/"
                    f"{len(self._buckets)} bucket(s) during backward; remaining buckets "
                    "ran serially in the epilogue."
                )
        self._backwards_this_step = 0
        self._unreduced_grad_versions.clear()
        self._armed = False
        self._backward_finalized = True
        if profile:
            print(
                "[LiteGen Zero1 reducer] reduce_scatter=%.3fs buckets=%d input_bytes=%d "
                "overlapped=%s overlapped_buckets=%d/%d"
                % (
                    self.last_timing["reduce_scatter"],
                    self.last_timing["buckets"],
                    self.last_timing["input_bytes"],
                    self.last_timing["overlapped"],
                    self.last_timing["overlapped_buckets"],
                    len(self._buckets),
                ),
                flush=True,
            )

    def _owned_grad_buffers(self):
        """Tensors holding this rank's reduce-scattered gradient partition.

        On the FP32 master path the reduced gradients are written straight into
        the optimizer's flat buffers and ``parameter.grad`` is released, so the
        flat buffers are the only valid source.  The BF16 legacy path keeps the
        reduced values in ``parameter.grad`` for owned parameters only.
        """

        if hasattr(self._flat_optimizer, "zero1_flat_grad_buffers"):
            return self._flat_optimizer.zero1_flat_grad_buffers()
        return [p.grad for p in self.model.parameters() if p.grad is not None]

    @torch.no_grad()
    def clip_grad_norm(self, max_norm, *, error_if_nonfinite=False):
        # Public callers may use this directly after loss.backward().  Ensure
        # the buffers below contain reduced gradients before measuring them.
        if not self._backward_finalized:
            self.finalize_backward()
        device = next(self.model.parameters()).device
        buffers = self._owned_grad_buffers()
        total = torch.zeros((), dtype=torch.float32, device=device)
        for buffer in buffers:
            total.add_(buffer.float().square().sum())
        # Each rank owns a disjoint partition, so summing the local sums of
        # squares yields the exact global squared norm.
        if dist.is_initialized() and self.world_size > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.process_group)
        norm = total.sqrt()
        if error_if_nonfinite and not bool(torch.isfinite(norm)):
            raise RuntimeError(
                "The total norm of order 2.0 for gradients is non-finite, so it "
                "cannot be clipped. To disable this error set error_if_nonfinite=False"
            )
        scale = min(1.0, float(max_norm) / (float(norm) + 1e-6))
        if scale < 1.0:
            for buffer in buffers:
                buffer.mul_(scale)
        return norm
