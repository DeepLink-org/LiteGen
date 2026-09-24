"""Select FSDP2 module targets and apply one-dimensional sharding.

Wrap strategies return deterministic module paths relative to the model root.
Those paths are checked for valid parameter ownership before the model is
mutated, then PyTorch's ``fully_shard`` is applied from nested modules toward
the root.
"""

from __future__ import annotations

import warnings
import weakref
from abc import ABC, abstractmethod
from typing import Iterable

from torch import distributed as dist
from torch import nn


class BaseWrapStrategy(ABC):
    """Select stable module paths without mutating or sharding a model."""

    @abstractmethod
    def select_paths(self, model: nn.Module) -> tuple[str, ...]:
        """Return target module FQNs in model traversal order.

        For a model whose root contains two repeated blocks, a concrete
        strategy can return ``("blocks.0", "blocks.1")``.  The paths are
        relative to ``model`` and are later resolved by
        :meth:`plan_sharding`; this method only selects paths and does
        not mutate the model or call ``fully_shard``.
        """

    @staticmethod
    def _has_parameter(module: nn.Module) -> bool:
        return any(True for _ in module.parameters())

    @staticmethod
    def _is_descendant(path: str, ancestor: str) -> bool:
        return bool(ancestor) and path.startswith(f"{ancestor}.")

    def plan_sharding(
        self,
        model: nn.Module,
        *,
        include_empty_parameter_units: bool = False,
    ) -> tuple[str, ...]:
        """Select and audit this strategy's FSDP2 module paths."""

        if not isinstance(model, nn.Module):
            raise TypeError("plan_sharding requires a torch.nn.Module")
        paths = tuple(self.select_paths(model))
        if len(set(paths)) != len(paths):
            raise ValueError("FSDP2 wrapping paths must be unique")
        if any(not isinstance(path, str) or path.startswith(".") for path in paths):
            raise ValueError("FSDP2 wrapping paths must be relative module FQNs")
        if not isinstance(self, (ManualWrapStrategy, ClassBasedWrapStrategy)):
            if any(self._is_descendant(path, other) for path in paths for other in paths if path != other):
                raise ValueError(f"automatic FSDP2 wrapping paths must not be nested: {paths}")

        named_parameters = list(model.named_parameters(remove_duplicate=False))
        parameter_by_name: dict[str, nn.Parameter] = {}
        aliases: dict[tuple, list[str]] = {}
        for name, parameter in named_parameters:
            if parameter.ndim == 0:
                raise ValueError(f"FSDP2 does not support scalar parameter {name!r}")
            if not parameter.is_meta and not parameter.is_contiguous():
                raise ValueError(f"FSDP2 requires contiguous parameter {name!r}")
            parameter_by_name[name] = parameter
            if parameter.is_meta:
                alias_key = ("meta", id(parameter))
            else:
                storage = parameter.untyped_storage()
                alias_key = (
                    "storage",
                    storage.data_ptr(),
                    parameter.storage_offset(),
                    parameter.numel(),
                    tuple(parameter.shape),
                )
            aliases.setdefault(alias_key, []).append(name)
        shared_parameter_groups = tuple(tuple(names) for names in aliases.values() if len(names) > 1)
        # FSDP2 shards parameters, not buffers. Buffers remain replicated, so a
        # non-contiguous buffer does not affect the parameter sharding plan.
        for path in paths:
            _resolve_module(model, path)
        units: list[str] = []
        owners: dict[str, str] = {}
        covered: set[str] = set()
        for path in sorted(paths, key=lambda item: (item.count("."), item), reverse=True):
            subtree = (
                set(parameter_by_name)
                if path == ""
                else {name for name in parameter_by_name if name == path or name.startswith(f"{path}.")}
            )
            own = tuple(name for name in subtree if name not in covered)
            own = tuple(name for name in parameter_by_name if name in own)
            if not own and not include_empty_parameter_units:
                continue
            units.append(path)
            owners.update({name: path for name in own})
            covered.update(subtree)
        units.sort(key=lambda path: (path.count("."), path))

        for shared_parameters in shared_parameter_groups:
            parameter_owners = {owners.get(name, "<root>") for name in shared_parameters}
            if len(parameter_owners) > 1:
                raise ValueError(f"shared parameters must belong to one FSDP2 unit: {shared_parameters}")

        return tuple(units)


class ManualWrapStrategy(BaseWrapStrategy):
    """Select caller-provided module paths, preserving their declared order."""

    def __init__(self, paths: Iterable[str]):
        self.paths = tuple(paths)
        if not self.paths or any(not isinstance(path, str) or not path for path in self.paths):
            raise ValueError("manual FSDP2 wrapping requires non-empty module paths")

    def select_paths(self, model: nn.Module) -> tuple[str, ...]:
        del model
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("manual FSDP2 wrapping paths must be unique")
        return self.paths


class ClassBasedWrapStrategy(BaseWrapStrategy):
    """Select modules by exact class names or qualified-name suffixes.

    A selector without a dot matches ``type(module).__name__``.  A dotted
    selector matches a complete suffix of the class's
    ``__module__ + '.' + __qualname__``; matching is always performed on path
    segments rather than arbitrary substrings.
    """

    def __init__(self, class_names: Iterable[str]):
        self.class_names = tuple(class_names)
        if not self.class_names or any(
            not isinstance(name, str) or not name or any(not part for part in name.split("."))
            for name in self.class_names
        ):
            raise ValueError("class-based FSDP2 wrapping requires non-empty class names")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class-based FSDP2 wrapping class names must be unique")

    def select_paths(self, model: nn.Module) -> tuple[str, ...]:
        matches: dict[str, list[tuple[str, str]]] = {name: [] for name in self.class_names}
        for path, module in model.named_modules():
            simple_name = type(module).__name__
            module_type = type(module)
            qualified_name = f"{module_type.__module__}.{module_type.__qualname__}"
            for selector in self.class_names:
                if "." not in selector:
                    matched = simple_name == selector
                else:
                    matched = qualified_name == selector or qualified_name.endswith(f".{selector}")
                if matched:
                    matches[selector].append((path, qualified_name))

        for selector, selector_matches in matches.items():
            if "." not in selector:
                continue
            qualified_names = sorted({qualified_name for _, qualified_name in selector_matches})
            if len(qualified_names) > 1:
                candidates = ", ".join(qualified_names)
                raise ValueError(
                    f"ambiguous class selector {selector!r}; it matches: {candidates}. "
                    "Please use a more specific qualified suffix."
                )

        paths = tuple(dict.fromkeys(path for selector in self.class_names for path, _ in matches[selector]))
        if not paths:
            selectors = ", ".join(self.class_names)
            raise ValueError(f"class-based FSDP2 wrapping found no matching modules for: {selectors}")
        if len(self.class_names) == 1 and "" in paths:
            return ("",)
        return paths


class RepeatedModuleWrapStrategy(BaseWrapStrategy):
    """Select structurally identical repeated children from one container."""

    def select_paths(self, model: nn.Module) -> tuple[str, ...]:
        def module_schema(module: nn.Module) -> tuple:
            parameters = tuple(
                (name, tuple(parameter.shape), str(parameter.dtype)) for name, parameter in module.named_parameters()
            )
            buffers = tuple((name, tuple(buffer.shape), str(buffer.dtype)) for name, buffer in module.named_buffers())
            children = tuple((name, type(child).__qualname__) for name, child in module.named_children())
            return type(module), parameters, buffers, children

        candidates: list[str] = []
        for parent_path, parent in model.named_modules():
            if any(parent_path == selected or self._is_descendant(parent_path, selected) for selected in candidates):
                continue
            grouped: dict[tuple, list[tuple[str, nn.Module]]] = {}
            for child_name, child in parent.named_children():
                if not self._has_parameter(child):
                    continue
                grouped.setdefault(module_schema(child), []).append((child_name, child))
            for children in grouped.values():
                if len(children) < 2:
                    continue
                candidates.extend(f"{parent_path}.{name}" if parent_path else name for name, _ in children)

        candidates = tuple(dict.fromkeys(candidates))
        if not candidates:
            raise ValueError("repeated FSDP2 wrapping could not find two identical sibling modules with parameters")
        return candidates


class SizeBasedWrapStrategy(BaseWrapStrategy):
    """Select deepest module subtrees whose parameter count meets a threshold."""

    def __init__(self, min_num_params: int):
        if not isinstance(min_num_params, int) or min_num_params <= 0:
            raise ValueError("min_num_params must be a positive integer")
        self.min_num_params = min_num_params

    def select_paths(self, model: nn.Module) -> tuple[str, ...]:
        candidates: list[str] = []
        for path, module in model.named_modules():
            if not path or not self._has_parameter(module):
                continue
            parameter_count = sum(parameter.numel() for parameter in module.parameters())
            if parameter_count >= self.min_num_params:
                candidates.append(path)

        selected = [
            path
            for path in candidates
            if not any(self._is_descendant(other, path) for other in candidates if other != path)
        ]
        if not selected:
            raise ValueError(
                f"size-based FSDP2 wrapping found no module with at least {self.min_num_params} parameters"
            )
        return tuple(selected)


def _resolve_module(model: nn.Module, path: str) -> nn.Module:
    try:
        module = model if path == "" else model.get_submodule(path)
    except AttributeError as exc:
        raise ValueError(f"FSDP2 wrapping path does not resolve to a module: {path!r}") from exc
    return module


_APPLIED_MODELS: weakref.WeakSet[nn.Module] = weakref.WeakSet()


def resolve_excluded_parameters(model: nn.Module, paths: Iterable[str]) -> set[nn.Parameter]:
    """Collect the parameters of ``paths`` for exclusion from every shard unit.

    FSDP2 neither shards an excluded parameter nor reduces its gradient, so an
    excluded module must be frozen: a trainable one would accumulate a
    different gradient on every rank, and the optimizer would then drive the
    replicas apart.
    """

    excluded: set[nn.Parameter] = set()
    for path in paths:
        if not isinstance(path, str) or not path:
            raise ValueError("FSDP2 exclude paths must be non-empty module FQNs")
        module = _resolve_module(model, path)
        parameters = list(module.parameters())
        if not parameters:
            raise ValueError(f"FSDP2 exclude path {path!r} owns no parameter")
        trainable = [name for name, parameter in module.named_parameters() if parameter.requires_grad]
        if trainable:
            raise ValueError(
                f"FSDP2 exclude path {path!r} owns trainable parameters {trainable}; FSDP2 does not "
                "reduce the gradients of excluded parameters, so an excluded module must be frozen"
            )
        excluded.update(parameters)
    return excluded


def apply_fsdp2_sharding(
    model: nn.Module,
    units: tuple[str, ...],
    *,
    mesh,
    mp_policy=None,
    reshard_after_forward=None,
    root_reshard_after_forward=None,
    last_unit_reshard_after_forward=None,
    ignored_params=None,
) -> nn.Module:
    """Apply FSDP2 sharding to planned module paths in bottom-up order.

    ``units`` must come from :meth:`BaseWrapStrategy.plan_sharding`; this
    function does not revalidate planning results.  It only checks that the
    same model has not already been applied, applies ``fully_shard`` to each
    path from deepest to shallowest, and applies a final root shard when no
    explicit root path is present.  ``ignored_params`` is forwarded to every
    call, including the root one, so excluded parameters are left replicated.
    ``root_reshard_after_forward`` and ``last_unit_reshard_after_forward``
    replace ``reshard_after_forward`` for the root unit and for the last
    non-root unit when they are not ``None``.
    """

    if model in _APPLIED_MODELS:
        raise ValueError("FSDP2 planner cannot be applied to the same model twice")
    from torch.distributed.fsdp import fully_shard

    def _kwargs(reshard):
        values = {"mesh": mesh, "reshard_after_forward": reshard}
        if mp_policy is not None:
            values["mp_policy"] = mp_policy
        if ignored_params:
            values["ignored_params"] = set(ignored_params)
        return values

    last_unit = None
    if last_unit_reshard_after_forward is not None:
        # Traversal order follows module registration, so it reflects which
        # unit runs last. The planned paths are ordered lexicographically
        # instead, where "layers.10" precedes "layers.9".
        traversal = {name: index for index, (name, _) in enumerate(model.named_modules())}
        candidates = [path for path in units if path != ""]
        if candidates:
            last_unit = max(candidates, key=lambda path: traversal[path])
        elif not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            warnings.warn(
                "LiteGen FSDP2: last_unit_reshard_after_forward has no effect because the "
                "sharding plan contains no unit below the root; use "
                "root_reshard_after_forward to control the root unit.",
                RuntimeWarning,
                stacklevel=2,
            )

    for path in sorted(units, key=lambda item: (item.count("."), item), reverse=True):
        module = _resolve_module(model, path)
        if ignored_params and not (set(module.parameters()) - set(ignored_params)):
            raise ValueError(f"FSDP2 unit {path!r} has every parameter excluded from sharding")
        reshard = reshard_after_forward
        if path == "" and root_reshard_after_forward is not None:
            reshard = root_reshard_after_forward
        elif path == last_unit:
            reshard = last_unit_reshard_after_forward
        fully_shard(module, **_kwargs(reshard))
    if "" not in units:
        root_reshard = reshard_after_forward if root_reshard_after_forward is None else root_reshard_after_forward
        fully_shard(model, **_kwargs(root_reshard))
    _APPLIED_MODELS.add(model)
    return model
