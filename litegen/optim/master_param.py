"""Small, allocation-conscious helpers for LiteGen master-parameter updates."""

import torch


@torch.no_grad()
def copy_grads_to_masters(masters, model_for_master, grad_buffers):
    """Attach casted local model gradients to master parameters.

    The list is already the Zero1 local shard. ``grad_buffers`` are persistent
    tensors, so conversion does not allocate on every step.
    """
    for master in masters:
        model_param = model_for_master[id(master)]
        grad = model_param.grad
        if grad is None:
            master.grad = None
            continue
        buffer = grad_buffers[id(master)]
        buffer.copy_(grad, non_blocking=True)
        master.grad = buffer


@torch.no_grad()
def copy_masters_to_model(masters, model_for_master):
    """Batch the dtype conversion boundary while preserving parameter identity."""
    for master in masters:
        model_for_master[id(master)].copy_(master, non_blocking=True)


@torch.no_grad()
def clear_master_grads(model_for_master, set_to_none=True):
    for model_param in model_for_master.values():
        if model_param.grad is not None:
            if set_to_none:
                model_param.grad = None
            else:
                model_param.grad.zero_()
