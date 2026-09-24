"""Process-group and DeviceMesh resources owned by LiteGen."""

from __future__ import annotations

import datetime

import torch
import torch.distributed.distributed_c10d as distributed_c10d
from torch import distributed as dist

from .group_initializer import (
    CommMode,
    DPGroupInitializer,
    InterNodeGroupInitializer,
    IntraNodeGroupInitializer,
)
from .parallel_plan import ParallelPlan
from .utils import EnvSetting, SingletonMeta


class CommContext(metaclass=SingletonMeta):
    """Own process groups and mesh resources for one LiteGen process.

    Parallel strategy and topology decisions are resolved into
    :class:`ParallelPlan` before they reach this class.  The context only
    performs distributed initialization, resource registration, and cleanup.
    """

    def __init__(self) -> None:
        self._local_ranks = {}
        self._global_ranks = {}
        self._world_sizes = {}
        self._ranks_in_group = {}
        self._groups = {}

        self._device_meshes = {}
        self._data_parallel_size = 1
        self._backend = None
        self._device_type = None
        self._local_world_size = 1
        self._owns_process_group = False
        self._group_topology = None

    def is_initialized(self) -> bool:
        """Return whether LiteGen owns an initialized default process group."""

        return self._owns_process_group and dist.is_initialized()

    def init_distributed_env(
        self,
        *,
        backend=None,
        dist_url="env://",
        timeout=1800,
        device_type="cuda",
        device_index=None,
    ) -> None:
        """Initialize and register the default process group.

        ``WORLD_SIZE``/``RANK``/``LOCAL_RANK`` are read from ``EnvSetting`` so
        launcher topology cannot be overridden by a second argument source.
        ``device_type`` controls device binding and is intentionally separate
        from the communication backend.  CPU/Gloo callers therefore do not
        accidentally execute CUDA-specific setup.
        """

        if dist.is_initialized():
            raise RuntimeError("torch.distributed is already initialized")
        world_size = EnvSetting.WORLD_SIZE
        rank = EnvSetting.RANK
        if world_size < 1:
            raise ValueError("world_size must be at least 1")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"rank ({rank}) must be in [0, {world_size})")
        if EnvSetting.LOCAL_WORLD_SIZE < 1:
            raise ValueError("local_world_size must be at least 1")
        self._local_world_size = EnvSetting.LOCAL_WORLD_SIZE

        device_type_parts = str(device_type).split(":", 1)
        normalized_device_type = device_type_parts[0].lower()
        if device_index is None and len(device_type_parts) == 2:
            device_index = int(device_type_parts[1])
        bound_device = None
        if normalized_device_type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device binding was requested but CUDA is unavailable")
            local_rank = EnvSetting.LOCAL_RANK
            if local_rank < 0 or local_rank >= self._local_world_size:
                local_rank = rank % self._local_world_size
            if world_size == 1 and device_index is not None:
                local_rank = device_index
            device_count = torch.cuda.device_count()
            if local_rank >= device_count:
                raise RuntimeError(
                    f"local rank {local_rank} exceeds the {device_count} visible CUDA device(s); "
                    "expose at least one device per local process"
                )
            torch.cuda.set_device(local_rank)
            bound_device = torch.device("cuda", local_rank)
        elif normalized_device_type != "cpu":
            raise NotImplementedError(f"distributed device type '{normalized_device_type}' is not implemented yet")

        self._backend = backend
        self._device_type = normalized_device_type
        self._owns_process_group = True
        try:
            group_timeout = datetime.timedelta(seconds=timeout)
            if bound_device is not None:
                # Process groups created later, such as the DeviceMesh
                # subgroups, otherwise keep c10d's independent NCCL default
                # rather than the configured timeout. First-use kernel
                # autotuning can exceed it.
                distributed_c10d.default_pg_nccl_timeout = group_timeout
            dist.init_process_group(
                backend=backend,
                init_method=dist_url,
                world_size=world_size,
                rank=rank,
                timeout=group_timeout,
                device_id=bound_device,
            )
            self._register_group(
                rank,
                world_size,
                dist.GroupMember.WORLD,
                list(range(world_size)),
                CommMode.GLOBAL,
            )
            self._global_ranks[CommMode.GLOBAL] = rank
        except Exception:
            self._reset_state()
            raise

    def _register_group(self, local_rank, world_size, process_group, ranks_in_group, mode) -> None:
        self._local_ranks[mode] = local_rank
        self._world_sizes[mode] = world_size
        self._groups[mode] = process_group
        self._ranks_in_group[mode] = ranks_in_group

    def get_group(self, comm_mode: CommMode):
        return self._groups[comm_mode]

    def get_world_size(self, comm_mode: CommMode):
        return self._world_sizes[comm_mode]

    def get_global_rank(self):
        return self._global_ranks[CommMode.GLOBAL]

    def get_local_rank(self, comm_mode: CommMode):
        return self._local_ranks[comm_mode]

    def get_ranks_in_group(self, comm_mode: CommMode):
        return self._ranks_in_group[comm_mode]

    def get_local_world_size(self):
        return self._local_world_size

    def get_intra_node_process_group(self):
        return self.get_group(CommMode.INTRA_NODE)

    def get_inter_node_process_group(self):
        return self.get_group(CommMode.INTER_NODE)

    def is_main_rank(self):
        return self.get_global_rank() == 0

    def init_groups(self, plan: ParallelPlan) -> None:
        """Create the raw groups required by the current DP-only runtime."""

        if not isinstance(plan, ParallelPlan):
            raise TypeError("CommContext.init_groups requires a ParallelPlan")
        if CommMode.GLOBAL not in self._groups:
            raise RuntimeError("the default process group must be initialized before creating groups")
        group_topology = (
            plan.world_size,
            plan.local_world_size,
            plan.tp_size,
            plan.sp_size,
            plan.cp_size,
            plan.pp_size,
        )
        if self._group_topology is not None:
            if self._group_topology != group_topology:
                raise RuntimeError("communication groups were already initialized with a different topology")
            return

        rank = self.get_global_rank()
        world_size = self.get_world_size(CommMode.GLOBAL)
        if world_size != plan.world_size:
            raise ValueError("ParallelPlan world_size does not match the initialized process group")
        if self._local_world_size != plan.local_world_size:
            raise ValueError("ParallelPlan local_world_size does not match the initialized runtime")
        self._data_parallel_size = world_size
        backend = self._backend or dist.get_backend()

        initializers = (
            DPGroupInitializer(rank, world_size, world_size, backend=backend),
            IntraNodeGroupInitializer(rank, world_size, plan.local_world_size, backend=backend),
            InterNodeGroupInitializer(rank, world_size, plan.local_world_size, backend=backend),
        )
        try:
            for initializer in initializers:
                self._register_group(*initializer.init_dist_group())
        except Exception:
            self._clear_group_state()
            raise
        self._group_topology = group_topology

    def init_device_mesh(self, plan: ParallelPlan):
        """Create and register the mesh described by ``plan``.

        A plan without a mesh (for example DDP or ZeRO1) intentionally returns
        ``None``.  Mesh metadata remains part of the immutable plan instead of
        being copied into parallel mutable caches.
        """

        if not isinstance(plan, ParallelPlan):
            raise TypeError("CommContext.init_device_mesh requires a ParallelPlan")
        if plan.mesh_shape is None:
            return None
        if plan not in self._device_meshes:
            from torch.distributed.device_mesh import init_device_mesh

            self._device_meshes[plan] = init_device_mesh(
                plan.device_type,
                plan.mesh_shape,
                mesh_dim_names=plan.mesh_dim_names,
            )
        return self._device_meshes[plan]

    def get_device_mesh(self, plan: ParallelPlan):
        return self._device_meshes[plan]

    def get_mesh_dim_names(self, plan: ParallelPlan):
        return plan.mesh_dim_names

    def get_mesh_shape(self, plan: ParallelPlan):
        return plan.mesh_shape

    def get_mesh_rank_matrix(self, plan: ParallelPlan):
        return plan.rank_matrix

    def _clear_group_state(self) -> None:
        self._local_ranks.clear()
        self._global_ranks.clear()
        self._world_sizes.clear()
        self._ranks_in_group.clear()
        self._groups.clear()
        self._data_parallel_size = 1
        self._group_topology = None

    def _reset_state(self) -> None:
        self._clear_group_state()
        self._device_meshes.clear()
        self._backend = None
        self._device_type = None
        self._local_world_size = 1
        self._owns_process_group = False

    def destroy(self, *, synchronize: bool = True) -> None:
        """Destroy LiteGen-owned distributed resources and reset the context.

        Initialization failure paths use ``synchronize=False`` because ranks
        may not have reached the same setup stage yet.
        """

        owns_process_group = self._owns_process_group
        try:
            if owns_process_group and dist.is_initialized():
                if synchronize:
                    dist.barrier()
                dist.destroy_process_group()
        finally:
            self._reset_state()
