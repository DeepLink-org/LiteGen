"""Scoped dispatch from PyTorch gradient clipping to LiteGen ZeRO-1."""

from __future__ import annotations

import functools
import warnings
import weakref

import torch

_PARAMETER_ENGINES = {}
_ORIGINAL_CLIP_GRAD_NORM = torch.nn.utils.clip_grad_norm_


def register_zero1_parameters(parameters, engine):
    """Associate parameters with an engine without keeping either alive."""

    engine_ref = weakref.ref(engine)
    for parameter in parameters:
        key = id(parameter)

        def remove(parameter_ref, *, key=key):
            current = _PARAMETER_ENGINES.get(key)
            if current is not None and current[0] is parameter_ref:
                _PARAMETER_ENGINES.pop(key, None)

        _PARAMETER_ENGINES[key] = (weakref.ref(parameter, remove), engine_ref)


def _engine_for(parameter):
    registered = _PARAMETER_ENGINES.get(id(parameter))
    if registered is None:
        return None
    parameter_ref, engine_ref = registered
    if parameter_ref() is not parameter:
        return None
    return engine_ref()


def _install_dispatch():
    current = torch.nn.utils.clip_grad_norm_
    if getattr(current, "_litegen_zero1_dispatch", False):
        return

    @functools.wraps(_ORIGINAL_CLIP_GRAD_NORM)
    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type=2.0,
        error_if_nonfinite=False,
        foreach=None,
    ):
        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        else:
            parameters = list(parameters)
        engines = {_engine_for(parameter) for parameter in parameters}
        engines.discard(None)
        if not engines:
            return _ORIGINAL_CLIP_GRAD_NORM(
                parameters,
                max_norm,
                norm_type,
                error_if_nonfinite=error_if_nonfinite,
                foreach=foreach,
            )
        if len(engines) != 1 or any(
            _engine_for(parameter) not in engines and parameter.requires_grad for parameter in parameters
        ):
            raise RuntimeError(
                "gradient clipping mixed LiteGen ZeRO-1 parameters with parameters "
                "from another model; clip each prepared model separately"
            )
        engine = engines.pop()
        supplied = {id(parameter) for parameter in parameters if parameter.requires_grad}
        if supplied != engine._managed_model_ids:
            raise RuntimeError(
                "LiteGen ZeRO-1 gradient clipping requires the complete prepared model "
                "parameter set; call gen.clip_grad_norm_(model.parameters(), max_norm)"
            )
        if float(norm_type) != 2.0:
            raise RuntimeError(
                "LiteGen ZeRO-1 currently supports L2 gradient clipping only; "
                "call gen.clip_grad_norm_(model.parameters(), max_norm) with norm_type=2"
            )
        if foreach is not None and getattr(engine, "rank", 0) == 0:
            warnings.warn(
                "LiteGen ZeRO-1 gradient clipping does not implement PyTorch's "
                "foreach selection; the supplied foreach value is ignored.",
                RuntimeWarning,
                stacklevel=2,
            )
        return engine.clip_grad_norm(max_norm, error_if_nonfinite=error_if_nonfinite)

    clip_grad_norm_._litegen_zero1_dispatch = True
    torch.nn.utils.clip_grad_norm_ = clip_grad_norm_
    # Keep the defining module in sync with the public re-export.
    torch.nn.utils.clip_grad.clip_grad_norm_ = clip_grad_norm_


# Install at LiteGen import time so subsequent ``from torch.nn.utils import ...``
# statements also receive the dispatcher. With an empty registry it is an exact
# pass-through for ordinary PyTorch parameters.
_install_dispatch()
