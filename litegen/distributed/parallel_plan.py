"""Resolved process-topology plans used by the distributed runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace

from litegen.utils.config import ParallelConfig


@dataclass(frozen=True)
class ParallelPlan:
    """Resolved parallel layout for one model or parallelized object.

    ``ParallelConfig`` is user-facing input.  This plan is the runtime
    representation after world-size and local-topology information are known.
    The plan may describe several axes at once; it is not one plan per axis.
    """

    strategy: str
    device_type: str
    backend: str | None
    world_size: int
    local_world_size: int
    tp_size: int = 1
    sp_size: int = 1
    cp_size: int = 1
    pp_size: int = 1
    mesh_shape: tuple[int, ...] | None = None
    mesh_dim_names: tuple[str, ...] = ()
    rank_matrix: tuple[int, ...] | tuple[tuple[int, ...], ...] | None = None

    @classmethod
    def from_config(
        cls,
        config: ParallelConfig,
        *,
        device_type: str,
        backend: str | None,
        world_size: int,
        local_world_size: int,
    ) -> "ParallelPlan":
        """Resolve a validated config into a runtime topology plan."""

        if not isinstance(config, ParallelConfig):
            raise TypeError("ParallelPlan requires a ParallelConfig")
        if world_size < 1:
            raise ValueError("world_size must be at least 1")
        if local_world_size < 1:
            raise ValueError("local_world_size must be at least 1")
        if world_size % local_world_size != 0:
            raise ValueError("world_size must be divisible by local_world_size for node-local process groups")

        sizes = {
            "tp_size": config.tp_size,
            "sp_size": config.sp_size,
            "cp_size": config.cp_size,
            "pp_size": config.pp_size,
        }
        for name, size in sizes.items():
            if size != 1:
                raise NotImplementedError(f"{name.removesuffix('_size')} parallelism is not implemented yet")

        plan = cls(
            strategy=config.strategy,
            device_type=str(device_type).split(":", 1)[0].lower(),
            backend=backend,
            world_size=world_size,
            local_world_size=local_world_size,
            **sizes,
        )
        if config.strategy == "fsdp2":
            return replace(
                plan,
                mesh_shape=(world_size,),
                mesh_dim_names=("shard",),
                rank_matrix=tuple(range(world_size)),
            )
        if config.strategy == "hsdp":
            node_count = world_size // local_world_size
            rank_matrix = tuple(
                tuple(range(node * local_world_size, (node + 1) * local_world_size)) for node in range(node_count)
            )
            return replace(
                plan,
                mesh_shape=(node_count, local_world_size),
                mesh_dim_names=("replicate", "shard"),
                rank_matrix=rank_matrix,
            )
        return plan
