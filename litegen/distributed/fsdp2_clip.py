"""Gradient-norm clipping for sharded parameters.

``torch.nn.utils.clip_grad_norm_`` accumulates the squared norms in the
gradient's own dtype, and FSDP2 keeps gradients in the parameter dtype. A
bf16 model therefore accumulates in bf16 and overestimates the global norm by
a rounding step, measured at 0.3% on the reference model in
``tests/integration/test_fsdp2_clip_grad_norm_gpu.py``. That overestimate
feeds straight into the clip coefficient, so every update is scaled down by
the same factor on every step that clips. This module accumulates in fp32
over the mesh dimensions the gradients are actually sharded on.
"""

from __future__ import annotations

import torch
from torch import distributed as dist
from torch.distributed.tensor import DTensor, Shard


def has_sharded_grads(parameters) -> bool:
    """Whether any parameter carries a sharded gradient."""

    return any(isinstance(parameter.grad, DTensor) for parameter in parameters)


def _sharded_squared_norm(grads) -> torch.Tensor:
    """Sum of squared gradients, reduced across the sharded mesh dimensions.

    Every gradient must be a ``DTensor``.  A plain one carries a value that no
    collective has reconciled, and adding it to the sharded total would make
    the norm differ per rank.  Excluded parameters are the one way to hold
    unsharded parameters under FSDP2, and they are required to be frozen, so
    they never reach this point.
    """

    by_group: dict[tuple, list[torch.Tensor]] = {}
    for grad in grads:
        if not isinstance(grad, DTensor):
            raise ValueError(
                "gradient clipping requires every gradient of a sharded model to be a DTensor, "
                f"got {type(grad).__name__}; parameters excluded from sharding must be frozen"
            )
        shard_dims = tuple(index for index, placement in enumerate(grad.placements) if isinstance(placement, Shard))
        if len(shard_dims) != 1:
            raise NotImplementedError(
                "gradient clipping supports parameters sharded on exactly one mesh dimension, "
                f"got placements {grad.placements!r}"
            )
        key = (id(grad.device_mesh), grad.device_mesh, shard_dims[0])
        by_group.setdefault(key, []).append(grad.to_local().float().pow(2).sum())

    total = None
    for (_, mesh, shard_dim), squares in by_group.items():
        group_total = torch.stack(squares).sum()
        dist.all_reduce(group_total, op=dist.ReduceOp.SUM, group=mesh.get_group(shard_dim))
        total = group_total if total is None else total + group_total
    return total


def clip_sharded_grad_norm_(parameters, max_norm) -> torch.Tensor:
    """Clip gradients to ``max_norm`` and return the global pre-clip norm.

    The returned norm is identical on every rank, and one coefficient scales
    every shard.
    """

    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    total_norm = _sharded_squared_norm(grads).sqrt()
    # Clamp rather than branch, matching torch's clip so no host synchronization
    # is introduced on the training step.
    coefficient = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
    for grad in grads:
        grad.mul_(coefficient.to(grad.dtype))
    return total_norm


__all__ = ["clip_sharded_grad_norm_", "has_sharded_grads"]
