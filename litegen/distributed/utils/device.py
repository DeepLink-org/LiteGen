"""Helpers for selecting and synchronizing the active accelerator."""

import torch


def get_device_module():
    """Return the available accelerator module, or ``None`` on CPU-only hosts."""

    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.npu
    if torch.cuda.is_available():
        return torch.cuda
    return None


def synchronize():
    """Synchronize the active accelerator when one is available."""

    device_module = get_device_module()
    if device_module is not None:
        device_module.synchronize()
