"""Contiguous per-group storage used by the LiteGen ZeRO-1 optimizer.

The storage object owns layout metadata and the tensors whose lifetime is
independent from AdamW.  In particular, gradients are lazy and are released
after each local update, matching the ZeRO-1 memory lifecycle.
"""

import torch
from torch import nn


class FlatGroupStorage:
    """One contiguous layout for one optimizer parameter group."""

    def __init__(self, params, *, master_dtype=torch.float32):
        self.params = list(params)
        self.master_dtype = master_dtype
        self.device = self.params[0].device if self.params else None
        self.numel = sum(parameter.numel() for parameter in self.params)
        self.master = torch.empty(self.numel, dtype=master_dtype, device=self.device)
        self.metadata = []
        self.master_params = []
        offset = 0
        for parameter in self.params:
            count = parameter.numel()
            self.master[offset : offset + count].copy_(parameter.detach().reshape(-1))
            view = self.master[offset : offset + count].view_as(parameter)
            self.master_params.append(nn.Parameter(view, requires_grad=True))
            self.metadata.append(
                {
                    "offset": offset,
                    "numel": count,
                    "shape": tuple(parameter.shape),
                    "dtype": str(parameter.dtype),
                }
            )
            offset += count
        self.grad = None
        self.state = None

    def ensure_grad(self):
        if self.grad is None and self.numel:
            self.grad = torch.empty_like(self.master)
        return self.grad

    def grad_view(self, index, parameter):
        meta = self.metadata[index]
        return self.grad[meta["offset"] : meta["offset"] + meta["numel"]].view_as(parameter)

    def ensure_state(self):
        if self.state is None:
            self.state = (torch.zeros_like(self.master), torch.zeros_like(self.master))
        return self.state

    def release_grad(self):
        self.grad = None
