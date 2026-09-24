import copy
import functools
import gc
import os
import random
import re
import warnings
from collections import OrderedDict, defaultdict
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

from litegen.offload.async_offload import async_offload_wrapper

from .checkpoint import (
    _load_dcp_model_state,
    _save_dcp_model_state,
    export_full_model,
    load_full_state,
    set_full_model_state,
)
from .distributed.comm_context import CommContext
from .distributed.fsdp2_clip import clip_sharded_grad_norm_, has_sharded_grads
from .distributed.fsdp2_sharding import (
    ClassBasedWrapStrategy,
    ManualWrapStrategy,
    RepeatedModuleWrapStrategy,
    SizeBasedWrapStrategy,
    _resolve_module,
    apply_fsdp2_sharding,
    resolve_excluded_parameters,
)
from .distributed.group_initializer import CommMode, ParallelMode
from .distributed.initialize import initialize_distributed_env
from .distributed.parallel_plan import ParallelPlan
from .distributed.zero1_checkpoint import load_zero1_checkpoint, save_zero1_checkpoint
from .distributed.zero1_engine import LiteGenZero1Engine
from .distributed.zero1_optimizer import (
    LiteGenZeroRedundancyOptimizer,
    MasterWeightZeroRedundancyOptimizer,
)
from .module_convert import ModuleConverter
from .optim.master_optimizer import _configured_master_optimizer
from .optim.prepare import (
    apply_backend,
    backend_matches,
    backend_options,
    capture_optimizer,
    load_zero1_master_state,
    map_param_groups,
    prepare_fsdp2_optimizer,
    prepare_rebuilt_optimizer,
    resolve_master_weights,
    validate_optimizer,
)
from .utils.config import FSDP2Config, MainConfig
from .utils.const_registry import ConstRegistry
from .utils.ema import ShardedEMA

_PRECISION_TO_DTYPE = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def _cast_model_dtype(model, dtype, *, exclude_paths=()):
    """Convert the model's floating-point tensors to ``dtype`` in place.

    Parameters and buffers are converted alike. A buffer the model keeps in a
    wider dtype is as much part of a requested whole-model conversion as a
    weight is, and LiteGen has no basis for ruling some tensors exempt on the
    workload's behalf: that judgement belongs to the caller, who makes it
    through ``exclude_paths`` or by converting the model before ``prepare``.

    Parameter objects keep their identity, because ``_prepare_model`` maps the
    caller's parameters onto the prepared ones by identity.
    """

    excluded = set()
    for path in exclude_paths:
        if not isinstance(path, str) or not path:
            raise ValueError("precision exclude paths must be non-empty module FQNs")
        try:
            subtree = model.get_submodule(path)
        except AttributeError as exc:
            raise ValueError(f"precision exclude path does not resolve to a module: {path!r}") from exc
        excluded.update(id(module) for module in subtree.modules())

    for module in model.modules():
        if id(module) in excluded:
            continue
        for parameter in module.parameters(recurse=False):
            if parameter.is_floating_point() and parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype)
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point() and buffer.dtype != dtype:
                setattr(module, name, buffer.to(dtype))


class LiteGen:
    """Coordinate LiteGen's explicit runtime lifecycle.

    A runtime is created from a configuration, then application-owned objects
    are passed through :meth:`prepare` before training begins.  Stateful
    application objects can be checked and tracked with :meth:`register`,
    model-only weights can be loaded with :meth:`load`, and distributed
    resources should be released with :meth:`shutdown`.

    The class also retains LiteGen's existing DDP/FSDP, EMA, activation
    optimization, and file-based checkpoint helpers.  It does not implement a
    directory-based full-checkpoint format.
    """

    def __init__(self, config: MainConfig):
        """Create a LiteGen runtime from a validated :class:`MainConfig`.

        Args:
            config: A validated :class:`~litegen.utils.config.MainConfig`,
                typically loaded from YAML with ``MainConfig.load_yaml``.

        Raises:
            TypeError: If ``config`` is not a :class:`MainConfig` instance.
            ValueError: If a configuration value fails validation.
            RuntimeError: If CUDA is explicitly requested but unavailable, or
                if a process group was initialized outside LiteGen.

        Notes:
            CUDA runtimes initialize LiteGen's distributed environment.  CPU
            runtimes intentionally avoid creating a process group, which keeps
            single-process validation lightweight.
        """
        self._closed = False
        self._prepared_objects = {}
        self._registered_objects = []
        self._trainable_parameter_ids = set()
        self._optimizer_parameter_ids = set()
        self._parameter_model_ids = {}
        self._model_parameter_ids = {}
        self._object_optimization = {}
        self._object_parallel_plans = {}
        self._parallel_plans = {}

        if not isinstance(config, MainConfig):
            raise TypeError("config must be a MainConfig instance; load it with MainConfig.load_yaml(...) first")
        self.config = config

        # experiment and filepath
        self.exp_name = config.exp_name
        self.checkpoint_dir = config.checkpoint_dir
        self.init_from = config.init_from
        self.resume_from = config.resume_from
        self.auto_resume = config.auto_resume

        self.runtime_config = config.runtime
        self.optimization_config = config.optimization
        self.general_optimization = self.optimization_config.resolve_profile("general")

        # algorithm optimizer
        self.learning_rate = config.lr
        self.weight_decay = config.weight_decay

        # General aliases are retained for internal helpers. Each model gets
        # its own resolved optimization spec during ``prepare``.
        self.allow_tf32 = self.general_optimization.precision.allow_tf32
        self.sp_size = self.general_optimization.parallel.sp_size
        self.fused_layernorm = self.general_optimization.kernels.fused_layernorm
        self.ac_offload = self.general_optimization.memory.activation_offload
        self.selective_ratio = self.general_optimization.memory.activation_checkpoint.selective_ratio

        # training settings
        self.global_seed = config.global_seed
        self.num_workers = config.num_workers
        self.pin_memory = config.pin_memory
        self.global_batch_size = config.global_batch_size
        self.max_steps = config.max_steps

        # ema
        self.ema_cfg = config.ema

        requested_device = config.runtime.device
        if requested_device is not None and requested_device.split(":", 1)[0].lower() == "npu":
            raise NotImplementedError("NPU runtime is reserved but not implemented yet")
        self.device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for LiteGen but no CUDA device is available")

        if dist.is_initialized():
            raise RuntimeError(
                "LiteGen requires a process group created by LiteGen itself; an external process group is already initialized"
            )
        if self.device.type == "cuda":
            self.parallel_plan = initialize_distributed_env(
                backend=config.runtime.distributed.backend,
                dist_url=config.runtime.distributed.dist_url,
                timeout=config.runtime.distributed.dist_timeout,
                device_type=str(self.device),
                parallel=self.general_optimization.parallel,
            )
            self._parallel_plans["general"] = self.parallel_plan
        else:
            self.parallel_plan = None
        self._validate_global_batch_size(self._data_parallel_size())

        self.set_random_seed(self.global_seed)
        self.module_converter = ModuleConverter(self.general_optimization)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32

        self.model = None
        self.models = []
        self.optimizer = None
        self.optimizers = []
        self.model_ema = None
        self._trainable_optimization = None
        self._ema_requires_full_params = False
        self.zero1_engine = None
        self.resume_step = 0
        self._init_loaded = False
        self._resume_model_loaded = False
        self._resume_optimizer_loaded = False

    def _data_parallel_size(self):
        """Return the data parallel world size, or ``1`` for CPU / single-process runtimes."""
        if self.device.type == "cuda" and CommContext().is_initialized():
            return CommContext().get_world_size(ParallelMode.DATA_PARALLEL)
        return 1

    def _resolve_parallel_plan(self, optimization, profile):
        """Resolve and register the plan selected for a prepare profile."""

        if profile in self._parallel_plans:
            return self._parallel_plans[profile]
        if self.device.type != "cuda" or not CommContext().is_initialized():
            return None

        context = CommContext()
        plan = ParallelPlan.from_config(
            optimization.parallel,
            device_type=str(self.device),
            backend=self.parallel_plan.backend,
            world_size=context.get_world_size(CommMode.GLOBAL),
            local_world_size=context.get_local_world_size(),
        )
        context.init_groups(plan)
        context.init_device_mesh(plan)
        self._parallel_plans[profile] = plan
        return plan

    def _validate_global_batch_size(self, dp_size):
        """Check that ``global_batch_size`` splits evenly across ``dp_size`` data parallel ranks.

        The per-rank data loader uses ``global_batch_size // dp_size`` samples
        per step, so a global batch smaller than, or not a multiple of, the
        data parallel size would silently drop samples or produce an empty
        batch.  The check runs at construction time so the error is raised
        before any model or dataset is prepared.

        Args:
            dp_size (int): Number of data parallel ranks.

        Raises:
            ValueError: If ``global_batch_size`` is not a positive multiple of
                ``dp_size``.
        """
        if dp_size <= 0 or self.global_batch_size % dp_size != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be a positive multiple of the data parallel"
                f" size ({dp_size}, i.e. world_size // sp_size with sp_size={self.sp_size}); each rank would get"
                f" {self.global_batch_size // dp_size if dp_size > 0 else 0} samples per step. Increase"
                " global_batch_size or reduce the number of data parallel ranks."
            )

    def set_random_seed(self, seed):
        """Seed NumPy, Python, and PyTorch random number generators.

        Args:
            seed (int): Seed shared by the host RNGs and, when available, all
                visible CUDA devices.
        """
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.manual_seed(seed)

    def _auto_get_transformers_module_list(self, model):
        if hasattr(model, "get_fsdp_wrap_module_list"):
            return model.get_fsdp_wrap_module_list()
        else:
            # find the module list that
            def find_repeated_module_lists(model):
                repeated_module_lists = []

                from collections import defaultdict

                def _check_module_list(module):
                    module_count = defaultdict(int)
                    for _, child in module.named_children():
                        if isinstance(child, nn.ModuleList):
                            for sub_module in child:
                                module_count[type(sub_module)] += 1
                            if len(module_count) == 1:
                                repeated_module_lists.append(child)
                        else:
                            _check_module_list(child)

                _check_module_list(model)
                return repeated_module_lists

            repeated_module_lists = find_repeated_module_lists(model)
            if len(repeated_module_lists) > 0:
                module_list = [list(modulelist) for modulelist in repeated_module_lists]
                return module_list
            else:
                return None

    def _setup_ddp_strategy_for_model(self, model: nn.Module, optimization=None) -> nn.Module:
        """Wrap a model according to a resolved optimization strategy."""

        optimization = optimization or self.general_optimization
        strategy = optimization.parallel.strategy
        if strategy in {"zero2", "hsdp", "fsdp2"}:
            raise NotImplementedError(f"parallel strategy '{strategy}' is not implemented yet")
        if self.device.type == "cpu" or not dist.is_initialized() or dist.get_world_size() <= 1:
            return model.to(self.device)
        if strategy == "zero1":
            return self._setup_zero1_model(model, optimization)
        if strategy == "ddp":
            return self._setup_ddp_model(model)
        if strategy != "fsdp1":
            raise ValueError(f"unsupported parallel strategy: {strategy}")

        auto_wrap_module = self._auto_get_transformers_module_list(model)
        if auto_wrap_module is None:
            auto_wrap_policy = None
            warnings.warn("Default auto_wrap_policy is used.")
        else:
            auto_wrap_policy = functools.partial(
                lambda_auto_wrap_policy,
                lambda_fn=lambda m: m in auto_wrap_module,
            )
        mixed = optimization.precision.fsdp2_mixed
        process_group = CommContext().get_group(CommMode.GLOBAL)
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            process_group=process_group,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=MixedPrecision(
                param_dtype=_PRECISION_TO_DTYPE.get(mixed.param_dtype),
                reduce_dtype=_PRECISION_TO_DTYPE.get(mixed.reduce_dtype),
            ),
            device_id=torch.cuda.current_device(),
            sync_module_states=True,
            limit_all_gathers=True,
            use_orig_params=True,
        )
        torch.cuda.synchronize()
        return model

    def _setup_zero1_model(self, model: nn.Module, optimization) -> nn.Module:
        """Install LiteGen's ZeRO-1 gradient engine instead of a DDP reducer.

        ZeRO-1 replaces DDP's allreduce with a bucketed ``reduce_scatter``
        that leaves each rank holding only the gradient shard its optimizer
        partition needs, so the returned model is not an actual
        ``DistributedDataParallel`` instance (``isinstance(model, DDP)`` is
        ``False``).  A ``.module`` self-reference is still attached below so
        code written against the DDP convention (``model.module.xxx``) keeps
        working unmodified; it is a plain instance attribute added via
        ``object.__setattr__``, not a registered submodule, so it does not
        appear in ``named_parameters()``/``state_dict()`` or change any
        parameter name.  The engine is bound to an optimizer later, in
        ``_prepare_zero1_optimizer``.
        """

        # Recheck mutable config objects as well as schema-validated profiles,
        # before model conversion or the initial WORLD broadcast can occur.
        optimization.parallel.validate_strategy_specific_config()
        if dist.is_initialized():
            LiteGenZero1Engine.validate_process_group(CommContext().get_group(ParallelMode.DATA_PARALLEL))
        # torch's ZeroRedundancyOptimizer requires one dense type across every
        # parameter it manages, so a model whose trainable parameters are
        # stored in several dtypes cannot be trained with ZeRO-1.
        trainable_by_dtype = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                trainable_by_dtype.setdefault(parameter.dtype, name)
        if len(trainable_by_dtype) > 1:
            found = ", ".join(f"{dtype} (e.g. {name})" for dtype, name in sorted(trainable_by_dtype.items(), key=str))
            raise ValueError(
                "LiteGen ZeRO-1 requires every trainable parameter to be stored in one dtype, "
                f"found {found}; convert the model before prepare, or set precision.cast_model "
                "without excluding trainable modules through precision.cast_exclude_paths"
            )
        zero1 = optimization.parallel.zero1_options()
        model = model.to(self.device)
        if zero1.normalize_parameter_layout:
            self._normalize_parameter_layout(model)
        if self.zero1_engine is not None:
            raise RuntimeError("LiteGen supports one ZeRO-1 model per runtime; a gradient engine is already installed")
        engine = LiteGenZero1Engine(
            model,
            bucket_size_mb=zero1.bucket_size_mb,
            overlap_comm=zero1.overlap_comm,
            release_grad_buffer=zero1.release_grad_buffer,
        )
        engine.broadcast_parameters()
        self.zero1_engine = engine
        object.__setattr__(model, "module", model)
        return model

    @staticmethod
    @torch.no_grad()
    def _normalize_parameter_layout(model: nn.Module) -> None:
        """Make trainable parameter storage contiguous before the layout is built."""

        for parameter in model.parameters():
            if parameter.requires_grad and not parameter.data.is_contiguous():
                parameter.data = parameter.data.contiguous()

    def _setup_ddp_model(self, model: nn.Module) -> nn.Module:
        """Install the explicit DDP path on the existing DATA group."""

        model = model.to(self.device)
        return DDP(
            model,
            device_ids=[torch.cuda.current_device()],
            process_group=CommContext().get_group(ParallelMode.DATA_PARALLEL),
        )

    def _setup_activation_checkpoint_for_model(self, model, optimization=None):
        optimization = optimization or self.general_optimization
        check_modules_list = self._auto_get_transformers_module_list(model)
        if not check_modules_list:
            return model
        block_idx = 0
        cut_off = 1 / 2
        p = 1 - optimization.memory.activation_checkpoint.selective_ratio

        def selective_checkpointing(submodule):
            nonlocal block_idx
            nonlocal cut_off
            if submodule in check_modules_list:
                block_idx += 1
                if block_idx * p >= cut_off:
                    cut_off += 1
                    return True
            return False

        # Activation checkpoint
        non_reentrant_wrapper = functools.partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            model, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=selective_checkpointing
        )

        return model

    def _setup_activation_offload_for_model(self, model):
        def offloading_check_fn(submodule):
            if isinstance(submodule, CheckpointWrapper):
                return True
            return False

        # Activation offload
        h2d_stream = torch.cuda.Stream()
        d2h_stream = torch.cuda.Stream()
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=partial(
                async_offload_wrapper, pin_memory=True, prefetch=True, h2d_stream=h2d_stream, d2h_stream=d2h_stream
            ),
            check_fn=offloading_check_fn,
        )

        return model

    def _setup_fsdp2_activation_checkpoint(self, model, module_units, selective_ratio, *, target_paths=()):
        """Checkpoint explicit module paths, or a subset of the planned units.

        Explicit targets are independent of the sharding units: checkpointing
        is commonly applied to submodules of a unit rather than to the unit.
        """
        if target_paths:
            targets = []
            for path in target_paths:
                if not isinstance(path, str) or not path:
                    raise ValueError("activation checkpoint target paths must be non-empty module FQNs")
                _resolve_module(model, path)
                targets.append(path)
            if len(set(targets)) != len(targets):
                raise ValueError("activation checkpoint target paths must be unique")
            return self._install_checkpoint_wrappers(model, targets, module_units)
        targets = []
        cut_off = 0.5
        for index, path in enumerate(module_units, 1):
            if index * (1 - selective_ratio) >= cut_off:
                targets.append(path)
                cut_off += 1
        return self._install_checkpoint_wrappers(model, targets, module_units)

    @staticmethod
    def _install_checkpoint_wrappers(model, targets, module_units):
        """Wrap ``targets`` in place and re-audit the planned sharding units."""

        # Install children before parents so nested planned paths keep their
        # meaning. The root may itself be an explicitly planned AC target.
        for path in sorted(targets, key=lambda item: (item.count("."), item), reverse=True):
            module = _resolve_module(model, path)
            wrapped = checkpoint_wrapper(module, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
            if path == "":
                model = wrapped
            else:
                parent_path, _, name = path.rpartition(".")
                setattr(_resolve_module(model, parent_path), name, wrapped)
        # Validate every unit before any fully_shard call; wrapping must not
        # change the path contract produced by the structural planner.
        for path in module_units:
            _resolve_module(model, path)
        return model

    def convert_module(self, model: nn.Module, optimization=None) -> nn.Module:
        """Apply the configured LiteGen module-conversion rules to a model.

        Conversion is performed before the distributed wrapper is installed.
        It is useful for replacing supported attention or normalization
        modules with LiteGen-compatible implementations while preserving the
        model object when no conversion rule applies.

        Args:
            model: Module to convert.

        Returns:
            The converted module.
        """
        optimization = optimization or self.general_optimization
        model = ModuleConverter(optimization)(model)

        return model

    def setup_ema_model(self, model_ema, optimization=None):
        """Configure the EMA model according to the active parallel strategy.

        Args:
            model_ema: Ordinary EMA source for DDP/FSDP1. The FSDP2 path
                creates state from the already prepared training model.

        Returns:
            The EMA model wrapped for the configured FSDP/EMA strategy, or the
            supplied model when no additional wrapping is required.

        Raises:
            AssertionError: If EMA was not enabled in the configuration.
        """
        assert self.ema_cfg.enable, "EMA model is not enabled."
        optimization = optimization or self._trainable_optimization or self.general_optimization
        if optimization.parallel.strategy == "fsdp1":
            model_ema = self._setup_ddp_strategy_for_model(model_ema, optimization)
            checkpoint = optimization.memory.activation_checkpoint
            if checkpoint.enabled and checkpoint.selective_ratio < 1:
                model_ema = self._setup_activation_checkpoint_for_model(model_ema, optimization)
            if checkpoint.enabled and checkpoint.selective_ratio < 1 and optimization.memory.activation_offload:
                model_ema = self._setup_activation_offload_for_model(model_ema)
        elif optimization.parallel.strategy in {"ddp", "zero1"}:
            group = CommContext().get_group(ParallelMode.DATA_PARALLEL) if CommContext().is_initialized() else None
            model_ema = ShardedEMA(self.model, group=group, device=self.device)
        elif optimization.parallel.strategy == "fsdp2":
            group = CommContext().get_group(ParallelMode.DATA_PARALLEL) if CommContext().is_initialized() else None
            model_ema = ShardedEMA(self.model, group=group, device=self.device)
        elif optimization.parallel.strategy == "hsdp":
            raise NotImplementedError("HSDP EMA is not implemented yet")
        else:
            pass

        return model_ema

    def _load_model_checkpoint(self, model):
        load_from = None
        is_resume = False
        if self.resume_from:
            assert self.auto_resume is False, "Error, auto_resume should be False when assigned resume in config."
            load_from = self.resume_from
            is_resume = True
            print(f"Resume checkpoint from the specified path: {load_from}")
        elif self.auto_resume:

            def load_latest_checkpoint(checkpoint_dir):
                checkpoint_pattern = re.compile(rf"{self.exp_name}_step(\d+)\.pth")

                max_step = -1
                latest_checkpoint = None

                for filename in os.listdir(checkpoint_dir):
                    match = checkpoint_pattern.match(filename)
                    if match:
                        step = int(match.group(1))
                        if step > max_step:
                            max_step = step
                            latest_checkpoint = filename

                if latest_checkpoint is not None:
                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                    return checkpoint_path
                else:
                    return None

            load_from = load_latest_checkpoint(self.checkpoint_dir)

            if load_from is not None:
                is_resume = True
                print(f"Auto resuming from: {load_from}")
            else:
                print(
                    "No checkpoint found by auto resuming mode, attempting to initialize from config.init_from:"
                    f" {self.init_from}"
                )
                load_from = self.init_from
                is_resume = False
        elif self.init_from:
            load_from = self.init_from
            is_resume = False
            print(f"Initialize from the specified path: {load_from}")

        if load_from is not None:
            model = self._load_model(model, "", load_from, is_resume=is_resume)
        else:
            print("No checkpoint specified for loading.")

        return model

    def _setup_sequence_parallel(self, model, sp_size=None):
        from .distributed.collective import (
            gather_from_sequence_parallel_region,
            scatter_to_sequence_parallel_region,
        )

        sp_size = self.sp_size if sp_size is None else sp_size
        assert sp_size >= 1
        # setup forward hook for the first and last block
        transformers_modules = self._auto_get_transformers_module_list(model)
        sp_size = CommContext().get_world_size(ParallelMode.SEQUENCE_PARALLEL)

        import inspect

        first_module_args_name = list(inspect.signature(transformers_modules[0].forward).parameters.keys())
        first_module_divisible_args = []
        for args_name in first_module_args_name:
            if "hidden_states" in args_name:
                first_module_divisible_args.append(True)
            else:
                first_module_divisible_args.append(False)

        def before_first_block(module, args):  # pylint: disable=W0613
            # TODO to consider the kwargs that contains the divisible arguments.
            new_args = []
            global divisible_args_shape_checker  # pylint: disable=W0601
            divisible_args_shape_checker = {}
            for i, is_divisible in enumerate(first_module_divisible_args):
                if is_divisible:
                    hidden_states = args[i]
                    eff_seq_len = hidden_states.size(1)
                    eff_seq_len_varname = first_module_args_name[i] + "_eff_seq_len"
                    globals()[eff_seq_len_varname] = eff_seq_len
                    if hidden_states.size(1) % sp_size != 0:
                        hidden_states = torch.cat(
                            [
                                hidden_states,
                                torch.zeros(
                                    [hidden_states.size(0), sp_size - eff_seq_len % sp_size, hidden_states.size(2)],
                                    dtype=hidden_states.dtype,
                                    device=hidden_states.device,
                                ),
                            ],
                            dim=1,
                        )
                    hidden_states = scatter_to_sequence_parallel_region(hidden_states, rank0_only=False)
                    new_args.append(hidden_states)
                    divisible_args_shape_checker[hidden_states.shape] = eff_seq_len
                else:
                    new_args.append(args[i])
            return tuple(new_args)

        def after_last_block(module, args, output):  # pylint: disable=W0613
            global divisible_args_shape_checker  # pylint: disable=W0602
            new_output = []
            for i in range(len(output)):
                if isinstance(output[i], torch.Tensor):
                    hidden_states = output[i]
                    if hidden_states.shape in divisible_args_shape_checker:
                        eff_seq_len = divisible_args_shape_checker[hidden_states.shape]
                        hidden_states = gather_from_sequence_parallel_region(hidden_states, rank0_only=True)
                        hidden_states = hidden_states[:, :eff_seq_len, :].contiguous()
                        new_output.append(hidden_states)
                else:
                    new_output.append(output[i])

            return tuple(new_output)

        def before_each_attention(module, args, kwargs):  # pylint: disable=W0613
            for i, is_divisible in enumerate(first_module_divisible_args):
                if is_divisible:
                    eff_seq_len_varname = first_module_args_name[i] + "_eff_seq_len"
                    eff_seq_len = globals()[eff_seq_len_varname]
                    kwargs[eff_seq_len_varname] = eff_seq_len

            return args, kwargs

        # register hook for transformer block
        transformers_modules[0].register_forward_pre_hook(before_first_block)
        transformers_modules[-1].register_forward_hook(after_last_block)

        find_attn_flag = False
        for transformer_module in transformers_modules:
            for _, module in transformer_module.named_modules():
                if isinstance(module, ConstRegistry().support_attention):
                    module.register_forward_pre_hook(before_each_attention, with_kwargs=True)
                    find_attn_flag = True

        assert find_attn_flag, "Error: No supported attention module found in the specified transformer modules."

        return model

    def _initialize_module(self, model: nn.Module):
        """
        initialize and setup for a module.
        """
        optimization = self.general_optimization
        assert isinstance(model, nn.Module)
        model_requires_grad = False
        for param in model.parameters():
            if param.requires_grad:
                model_requires_grad = True
                break
        if model_requires_grad:
            assert self.model is None, (
                "Only one module that contains trainable parameters is allowed, but got multiple."
            )
            # setup sequence parallel
            model = self.convert_module(model, optimization)

            if optimization.parallel.sp_size > 1:
                model = self._setup_sequence_parallel(model, optimization.parallel.sp_size)

            if self.ema_cfg.enable:
                model_ema = copy.deepcopy(model)
            else:
                model_ema = None

            # load checkpoint
            model = self._load_model_checkpoint(model)
            # setup module
            model = self._setup_ddp_strategy_for_model(model, optimization)
            checkpoint = optimization.memory.activation_checkpoint
            if checkpoint.enabled and checkpoint.selective_ratio < 1:
                model = self._setup_activation_checkpoint_for_model(model, optimization)
            if optimization.memory.activation_offload:
                model = self._setup_activation_offload_for_model(model)
            self.model = model

            # setup ema
            if self.ema_cfg.enable:
                if self.auto_resume:
                    assert not self.ema_cfg.resume_from, (
                        "Error: 'resume_from' of ema should not be set when 'auto_resume' is enabled."
                    )
                load_from = getattr(self.ema_cfg, "resume_from", None)
                if load_from is None and self.auto_resume:

                    def load_latest_checkpoint(checkpoint_dir):
                        checkpoint_pattern = re.compile(rf"{self.exp_name}_step(\d+)\.pth")

                        max_step = -1
                        latest_checkpoint = None

                        for filename in os.listdir(checkpoint_dir):
                            match = checkpoint_pattern.match(filename)
                            if match:
                                step = int(match.group(1))
                                if step > max_step:
                                    max_step = step
                                    latest_checkpoint = filename

                        if latest_checkpoint is not None:
                            checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                            return checkpoint_path
                        else:
                            return None

                    model_checkpoint_filename = load_latest_checkpoint(self.checkpoint_dir)
                    model_ckpt_fp_wo_ext, _ = os.path.splitext(model_checkpoint_filename)
                    ema_filename = f"{model_ckpt_fp_wo_ext}.ema.pth"
                    load_from = ema_filename
                self.model_ema = self.setup_ema_model(model_ema, optimization)
                if load_from is not None:
                    self.model_ema = self._load_ema(self.model_ema, filepath=load_from, strict=True)
                if load_from is None:
                    self.update_ema(decay=0)
        else:
            model = model.to(self.device)

        return model

    def _load_model(self, model, output_folder, filename, is_resume=False, strict=True):
        resume_step = torch.tensor(0, dtype=torch.long, device=self.device)
        if CommContext().get_global_rank() == 0:
            state_dict = torch.load(
                os.path.join(output_folder, filename),
                map_location="cpu",
                weights_only=True,
            )
            if "step" in state_dict.keys():
                if is_resume:
                    resume_step = torch.tensor(state_dict["step"], dtype=torch.long, device=self.device)
                state_dict.pop("step")
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
            print("Model initialization result:")
            print(f"  Missing keys: {missing_keys}")
            print(f"  Unexpected keys: {unexpected_keys}")
        dist.broadcast(resume_step, src=0)
        self.resume_step = resume_step.item()
        dist.barrier()
        return model

    def _load_ema(self, model_ema, filepath, strict=True):
        state = (
            torch.load(filepath, map_location="cpu", weights_only=True)
            if CommContext().get_global_rank() == 0
            else None
        )
        if isinstance(model_ema, ShardedEMA):
            model_ema.load_state_dict(state)
        elif CommContext().get_global_rank() == 0:
            missing_keys, unexpected_keys = model_ema.load_state_dict(state, strict=strict)
            if CommContext().get_global_rank() == 0:
                print("Model EMA initialization result:")
                print(f"  Missing keys: {missing_keys}")
                print(f"  Unexpected keys: {unexpected_keys}")
        if dist.is_initialized():
            dist.barrier()
        return model_ema

    def save_model(self, output_folder=None, filename=None, step=None):
        """Save the canonical tensor-only model state.

        The state is gathered with PyTorch's distributed state-dict utilities;
        rank zero writes one file.  When ``filename`` is omitted, the file name
        is derived from ``exp_name`` and ``step``.

        Args:
            output_folder (str or os.PathLike, optional): Destination
                directory.  Defaults to ``checkpoint_dir`` from the config.
            filename (str, optional): Output file name.  Defaults to
                ``<exp_name>_step<step>.pth`` when a step is supplied, or
                ``<exp_name>.pth`` otherwise.
            step (int, optional): Training step used only in the generated
                filename; it is not written into the model mapping.
        """
        if output_folder is None:
            output_folder = self.checkpoint_dir
        if filename is None:
            filename = f"{self.exp_name}_step{step}.pth" if step is not None else f"{self.exp_name}.pth"
        elif step is not None:
            warnings.warn("step is ignored when filename is provided", UserWarning, stacklevel=2)
        export_full_model(
            self.model,
            os.path.join(output_folder, filename),
            format="safetensors" if str(filename).endswith(".safetensors") else "pth",
            comm_context=CommContext() if CommContext().is_initialized() else None,
        )

    def save_model_state(self, path, *, model, optimizer=None, ema=None):
        """Save an FSDP2 or DDP model and optional associated state with DCP.

        DDP EMA is not supported by this interface; use :meth:`save_ema` for
        the existing DDP ShardedEMA file format.
        """

        self._ensure_open()
        return _save_dcp_model_state(path, model, optimizer=optimizer, ema=ema)

    def load_model_state(self, path, *, model, optimizer=None, ema=None):
        """Load an FSDP2 or DDP model and optional associated state with DCP.

        DDP EMA is not supported by this interface; use :meth:`_load_ema` for
        the existing DDP ShardedEMA file format.
        """

        self._ensure_open()
        return _load_dcp_model_state(path, model, optimizer=optimizer, ema=ema)

    def save_ema(self, output_folder=None, filename=None, step=None):
        """Save the consolidated EMA state using the legacy file format.

        Args:
            output_folder (str or os.PathLike, optional): Destination
                directory.  Defaults to ``checkpoint_dir`` from the config.
            filename (str, optional): Output file name.  Defaults to
                ``<exp_name>_step<step>.ema.pth`` when a step is supplied, or
                ``<exp_name>.ema.pth`` otherwise.
            step (int, optional): Training step used in the default filename.

        Note:
            All distributed ranks participate in state gathering and the
            process-group barrier; rank zero writes the file.
        """
        state_dict = (
            self.model_ema.state_dict()
            if isinstance(self.model_ema, ShardedEMA)
            else get_model_state_dict(self.model_ema, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        )
        if output_folder is None:
            output_folder = self.checkpoint_dir
        if filename is None:
            if step is None:
                filename = f"{self.exp_name}.ema.pth"
            else:
                filename = f"{self.exp_name}_step{step}.ema.pth"

        if CommContext().get_global_rank() == 0:
            os.makedirs(output_folder, exist_ok=True)
            torch.save(state_dict, os.path.join(output_folder, filename))
        del state_dict
        dist.barrier()

    def save_optimizer(self, output_folder=None, filename=None, step=None, *, state_format="auto"):
        """Save optimizer state; ZeRO-1 defaults to a rank-local manifest.

        Args:
            output_folder (str or os.PathLike, optional): Destination
                directory.  Defaults to ``checkpoint_dir`` from the config.
            filename (str, optional): Output file name.  Defaults to
                ``<exp_name>_step<step>.optim_state.pth`` when a step is
                supplied, or ``<exp_name>.optim_state.pth`` otherwise.
            step (int, optional): Training step used in the default filename.
            state_format (str): ``auto`` selects rank-local shards for ZeRO-1;
                ``full`` explicitly exports a consolidated checkpoint. Other
                strategies retain their existing full format.

        Note:
            This helper saves optimizer state separately from model and EMA
            files; it does not create a combined checkpoint.  Under ZeRO-1,
            the default file is a small manifest pointing to sibling rank
            shards. ``resume_from`` / ``auto_resume`` retain the same naming
            convention and also read existing full exports. Call on every rank.
        """
        if state_format not in {"auto", "local", "full"}:
            raise ValueError(f"Unknown optimizer state_format: {state_format}")
        if output_folder is None:
            output_folder = self.checkpoint_dir
        if filename is None:
            if step is None:
                filename = f"{self.exp_name}.optim_state.pth"
            else:
                filename = f"{self.exp_name}_step{step}.optim_state.pth"

        if self.zero1_engine is not None:
            if state_format == "full":
                warnings.warn(
                    "ZeRO-1 full export materializes all master weights and moments; use local for large training checkpoints",
                    stacklevel=2,
                )
            return save_zero1_checkpoint(
                self.model,
                self.optimizer,
                os.path.join(output_folder, filename),
                state_format="full" if state_format == "full" else "local",
            )
        if state_format == "local":
            raise ValueError("state_format=local is currently supported only for ZeRO-1")
        state_dict = get_optimizer_state_dict(
            self.model,
            self.optimizer,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        comm_context = CommContext()
        distributed = comm_context.is_initialized()
        rank = comm_context.get_global_rank() if distributed else 0
        if rank == 0:
            os.makedirs(output_folder, exist_ok=True)
            torch.save(state_dict, os.path.join(output_folder, filename))

        del state_dict
        if distributed:
            dist.barrier(group=comm_context.get_group(CommMode.GLOBAL))

    def _load_optimizer(self, optimizer, checkpoint_path):
        if self.zero1_engine is not None:
            return self._load_zero1_optimizer(optimizer, checkpoint_path)
        rank = CommContext().get_global_rank() if CommContext().is_initialized() else 0
        if rank == 0:
            state_dict = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        else:
            state_dict = {}
        # CPU or single-process path: restore state locally without collectives.
        if not dist.is_initialized():
            current = optimizer.state_dict()
            incoming_groups = state_dict.get("param_groups", ())
            if len(incoming_groups) != len(current["param_groups"]):
                raise ValueError("optimizer state has a different parameter-group count")
            incoming_state = state_dict.get("state", {})
            for incoming_group, current_group in zip(incoming_groups, current["param_groups"]):
                names = incoming_group.get("params", ())
                parameter_ids = current_group["params"]
                if len(names) != len(parameter_ids):
                    raise ValueError("optimizer state parameter groups do not match the prepared model")
                for name, parameter_id in zip(names, parameter_ids):
                    if name in incoming_state:
                        current["state"][parameter_id] = copy.deepcopy(incoming_state[name])
            optimizer.load_state_dict(current)
        else:
            # Distributed path: let the DCP setter map and broadcast full state.
            from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

            result = set_optimizer_state_dict(
                self.model,
                optimizer,
                state_dict,
                options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True),
            )
            if result is not None and (
                getattr(result, "missing_keys", None) or getattr(result, "unexpected_keys", None)
            ):
                raise ValueError(
                    f"optimizer state is incompatible: missing={result.missing_keys}, "
                    f"unexpected={result.unexpected_keys}"
                )
        if CommContext().is_initialized():
            dist.barrier(group=CommContext().get_group(CommMode.GLOBAL))
        return optimizer

    def _load_zero1_optimizer(self, optimizer, checkpoint_path):
        """Load a local manifest or full export on all optimizer ranks."""
        load_zero1_checkpoint(self.model, optimizer, checkpoint_path)
        return optimizer

    def load_optimizer_state(self, optimizer):
        """Load optimizer state selected by the legacy resume configuration.

        The method derives an optimizer filename from ``resume_from`` or the
        latest model checkpoint selected by ``auto_resume``.  If no matching
        checkpoint is configured, the optimizer is returned unchanged.

        Args:
            optimizer: Optimizer whose state should be restored.

        Returns:
            The supplied optimizer, with its state loaded when a matching file
            is found.
        """

        def get_optimizer_filename(model_checkpoint_filename):
            model_ckpt_fp_wo_ext, _ = os.path.splitext(model_checkpoint_filename)
            optimizer_filename = f"{model_ckpt_fp_wo_ext}.optim_state.pth"

            return optimizer_filename

        load_from = None
        if self.resume_from:
            assert self.auto_resume is False, "Error, auto_resume should be False when assigned resume in config."
            load_from = get_optimizer_filename(self.resume_from)
        elif self.auto_resume:

            def load_latest_checkpoint(checkpoint_dir):
                checkpoint_pattern = re.compile(rf"{self.exp_name}_step(\d+)\.pth")

                max_step = -1
                latest_checkpoint = None

                for filename in os.listdir(checkpoint_dir):
                    match = checkpoint_pattern.match(filename)
                    if match:
                        step = int(match.group(1))
                        if step > max_step:
                            max_step = step
                            latest_checkpoint = filename

                if latest_checkpoint is not None:
                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                    return checkpoint_path
                else:
                    return None

            load_model_from = load_latest_checkpoint(self.checkpoint_dir)
            if load_model_from is None:
                print(
                    "No model checkpoint found by auto resuming mode, attempting to initialize"
                    f" from config.init_from: {self.init_from}, and the optimizer state"
                    " will not be resumed."
                )
                load_from = None
            else:
                load_from = get_optimizer_filename(load_model_from)

        if load_from is not None:
            print(f"Resume the optimizer state from {load_from}")
            optimizer = self._load_optimizer(optimizer, load_from)
        else:
            print("No optimizer state checkpoint for loading.")

        return optimizer

    @torch.no_grad()
    def update_ema(self, decay=None):
        """Update the configured EMA parameters from the trainable model.

        Args:
            decay (float): EMA decay factor.  A value close to one gives more
                weight to the previous EMA state; ``0`` copies the current
                model into EMA.

        Raises:
            AssertionError: If EMA is disabled.
        """
        assert self.ema_cfg.enable, "EMA model is not enabled."
        if decay is None:
            decay = self.ema_cfg.decay
        model = self.model
        if self._ema_requires_full_params or not isinstance(self.model_ema, ShardedEMA):
            ema_params = OrderedDict(self.model_ema.named_parameters())
            source_model = model.module if isinstance(model, DDP) else model
            model_params = OrderedDict(source_model.named_parameters())
            assert set(ema_params.keys()) == set(model_params.keys())

            for name, param in model_params.items():
                ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
        elif isinstance(self.model_ema, ShardedEMA):
            self.model_ema.update(model, decay=decay)

    def _initialize_dataset(self, obj):
        assert isinstance(obj, ConstRegistry().support_datasets), (
            f"only support dataset with type {ConstRegistry().support_datasets}, but got {type(obj)}"
        )

        def get_train_sampler(dataset, rank, world_size, global_batch_size, max_steps, resume_step, seed):
            sample_indices = torch.empty([max_steps * global_batch_size // world_size], dtype=torch.long)
            epoch_id, fill_ptr, offs = 0, 0, 0

            while fill_ptr < sample_indices.size(0):
                g = torch.Generator()
                g.manual_seed(seed + epoch_id)
                epoch_sample_indices = torch.randperm(len(dataset), generator=g)
                epoch_id += 1
                epoch_sample_indices = epoch_sample_indices[(rank + offs) % world_size :: world_size]
                offs = (offs + world_size - len(dataset) % world_size) % world_size
                epoch_sample_indices = epoch_sample_indices[: sample_indices.size(0) - fill_ptr]
                sample_indices[fill_ptr : fill_ptr + epoch_sample_indices.size(0)] = epoch_sample_indices
                fill_ptr += epoch_sample_indices.size(0)

            return sample_indices[resume_step * global_batch_size // world_size :].tolist()

        def default_collate_fn(samples):
            image = [x[0] for x in samples]
            caps = [x[1] for x in samples]
            return image, caps

        sampler = get_train_sampler(
            obj,
            CommContext().get_local_rank(ParallelMode.DATA_PARALLEL),
            CommContext().get_world_size(ParallelMode.DATA_PARALLEL),
            self.global_batch_size,
            self.max_steps,
            self.resume_step,
            self.global_seed,
        )
        local_batch_size = self.global_batch_size // CommContext().get_world_size(ParallelMode.DATA_PARALLEL)

        collate_fn = getattr(obj, "collate_fn", default_collate_fn)
        dataloader = DataLoader(
            obj,
            batch_size=local_batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_fn,
        )
        return dataloader

    def _initialize_func_compile(self, func):
        func = torch.compile(func)
        return func

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("LiteGen has been shut down")

    @staticmethod
    def _classify(obj):
        if isinstance(obj, nn.Module):
            return "model"
        if isinstance(obj, torch.optim.Optimizer):
            return "optimizer"
        if isinstance(obj, DataLoader):
            return "data_loader"
        if isinstance(obj, torch.utils.data.Dataset):
            return "dataset"
        return None

    @staticmethod
    def _state_protocol(obj):
        """Return whether ``obj`` implements the state serialization protocol."""
        return callable(getattr(obj, "state_dict", None)) and callable(getattr(obj, "load_state_dict", None))

    @staticmethod
    def _optimizer_compatibility_key(optimization):
        # Precision is omitted: it configures each model on its own, and the
        # master-weight decision follows the stored dtype of the parameters.
        return {
            "parallel": optimization.parallel.to_dict(),
            "optimizer": optimization.optimizer.to_dict(),
        }

    def _optimization_for_optimizer(self, optimizer, explicit_optimization=None):
        """Resolve an optimizer spec from its prepared model parameters."""
        owner_specs = []
        for group in optimizer.param_groups:
            for parameter in group.get("params", ()):
                mapped = self._prepared_objects.get(id(parameter), parameter)
                spec = self._object_optimization.get(id(parameter)) or self._object_optimization.get(id(mapped))
                if spec is not None and all(spec is not existing for existing in owner_specs):
                    owner_specs.append(spec)

        if explicit_optimization is not None:
            if owner_specs:
                expected = self._optimizer_compatibility_key(explicit_optimization)
                if any(self._optimizer_compatibility_key(spec) != expected for spec in owner_specs):
                    raise ValueError(
                        "optimizer strategy is incompatible with the parallel strategies of its model parameters"
                    )
            return explicit_optimization

        if not owner_specs:
            return self.general_optimization
        expected = self._optimizer_compatibility_key(owner_specs[0])
        if any(self._optimizer_compatibility_key(spec) != expected for spec in owner_specs[1:]):
            raise ValueError("one optimizer cannot manage models with incompatible optimization profiles")
        return owner_specs[0]

    def _prepare_model(
        self,
        model,
        optimization,
        *,
        parallel_plan=None,
        create_ema=False,
        initial_state=None,
        apply_initial_state=False,
    ):
        original_parameters = list(model.named_parameters())
        source_frozen = bool(original_parameters) and not any(
            parameter.requires_grad for _, parameter in original_parameters
        )
        if any(parameter.is_meta for parameter in model.parameters()):
            if not hasattr(model, "to_empty"):
                raise RuntimeError(f"model {type(model).__name__} does not support meta materialization")
            model.to_empty(device=self.device)
            for module in model.modules():
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()

        model = self.convert_module(model, optimization)
        local_sp_size = optimization.parallel.sp_size
        if local_sp_size > 1:
            model = self._setup_sequence_parallel(model, local_sp_size)

        model = model.to(device=self.device)
        if optimization.precision.cast_model is not None:
            _cast_model_dtype(
                model,
                _PRECISION_TO_DTYPE[optimization.precision.cast_model],
                exclude_paths=optimization.precision.cast_exclude_paths,
            )
        if source_frozen:
            model.requires_grad_(False)
        if apply_initial_state:
            set_full_model_state(
                model,
                initial_state,
                comm_context=CommContext() if CommContext().is_initialized() else None,
            )

        trainable = any(parameter.requires_grad for parameter in model.parameters())
        has_parameters = any(True for _ in model.parameters())
        # DDP/FSDP1 EMA still needs an ordinary source copy before wrappers are
        # installed; FSDP2 EMA copies the prepared model's local DTensor data.
        ema_source = (
            copy.deepcopy(model)
            if create_ema and trainable and optimization.parallel.strategy not in {"fsdp2", "hsdp"}
            else None
        )
        checkpoint = optimization.memory.activation_checkpoint
        if optimization.parallel.strategy not in {"fsdp2", "hsdp"}:
            modules = self._auto_get_transformers_module_list(model)
            if modules and checkpoint.enabled and checkpoint.selective_ratio < 1:
                model = self._setup_activation_checkpoint_for_model(model, optimization)
                if optimization.memory.activation_offload:
                    model = self._setup_activation_offload_for_model(model)

        if has_parameters and optimization.parallel.strategy in {"fsdp2", "hsdp"}:
            if parallel_plan is None:
                raise RuntimeError(f"{optimization.parallel.strategy} requires a registered DeviceMesh")
            expected_mesh_dim_names = (
                ("shard",) if optimization.parallel.strategy == "fsdp2" else ("replicate", "shard")
            )
            if parallel_plan.mesh_dim_names != expected_mesh_dim_names:
                raise ValueError(
                    f"{optimization.parallel.strategy} requires a DeviceMesh with dimensions "
                    f"{expected_mesh_dim_names!r}"
                )
            if optimization.parallel.strategy == "hsdp" and parallel_plan.mesh_shape[0] < 2:
                raise ValueError("hsdp requires at least two nodes")
            fsdp2 = optimization.parallel.fsdp2 or FSDP2Config()
            if fsdp2.wrap_strategy == "manual":
                wrap_strategy = ManualWrapStrategy(fsdp2.wrap_paths)
            elif fsdp2.wrap_strategy == "repeated":
                wrap_strategy = RepeatedModuleWrapStrategy()
            elif fsdp2.wrap_strategy == "size_based":
                wrap_strategy = SizeBasedWrapStrategy(fsdp2.min_num_params)
            elif fsdp2.wrap_strategy == "class_based":
                wrap_strategy = ClassBasedWrapStrategy(fsdp2.wrap_class_names)
            else:  # pragma: no cover - validated by ParallelConfig
                raise ValueError(f"unsupported FSDP2 wrap strategy: {fsdp2.wrap_strategy}")
            module_units = wrap_strategy.plan_sharding(
                model,
                include_empty_parameter_units=fsdp2.allow_empty_param_unit_sharding,
            )
            # Resolve exclusions before checkpointing so the audit runs against
            # the planned module tree rather than checkpoint wrappers.
            ignored_params = resolve_excluded_parameters(model, fsdp2.exclude_paths) if fsdp2.exclude_paths else None
            # Plan against the converted model, then checkpoint those paths
            # before FSDP2 changes module types and parameter representations.
            if checkpoint.enabled and (checkpoint.target_paths or checkpoint.selective_ratio < 1):
                model = self._setup_fsdp2_activation_checkpoint(
                    model,
                    module_units,
                    checkpoint.selective_ratio,
                    target_paths=checkpoint.target_paths,
                )
            from torch.distributed.fsdp import MixedPrecisionPolicy

            mixed = optimization.precision.fsdp2_mixed
            mp_policy = MixedPrecisionPolicy(
                param_dtype=_PRECISION_TO_DTYPE.get(mixed.param_dtype),
                reduce_dtype=_PRECISION_TO_DTYPE.get(mixed.reduce_dtype),
                output_dtype=_PRECISION_TO_DTYPE.get(mixed.output_dtype),
                cast_forward_inputs=mixed.cast_forward_inputs,
            )
            model = apply_fsdp2_sharding(
                model,
                module_units,
                mesh=CommContext().get_device_mesh(parallel_plan),
                mp_policy=mp_policy,
                reshard_after_forward=fsdp2.reshard_after_forward,
                root_reshard_after_forward=fsdp2.root_reshard_after_forward,
                last_unit_reshard_after_forward=fsdp2.last_unit_reshard_after_forward,
                ignored_params=ignored_params,
            )
        elif trainable and self.device.type == "cuda" and dist.is_initialized() and dist.get_world_size() > 1:
            model = self._setup_ddp_strategy_for_model(model, optimization)
        else:
            model = model.to(self.device)

        prepared_parameters = list(model.named_parameters())
        by_name = {name: parameter for name, parameter in prepared_parameters}
        for index, (name, parameter) in enumerate(original_parameters):
            prepared = by_name.get(name)
            if prepared is None and index < len(prepared_parameters):
                prepared = prepared_parameters[index][1]
            if prepared is not None:
                self._prepared_objects[id(parameter)] = prepared
                self._prepared_objects[id(prepared)] = prepared
                self._object_optimization[id(parameter)] = optimization
                self._object_optimization[id(prepared)] = optimization
        return model, ema_source

    def _prepare_zero1_optimizer(self, template, optimization, use_master):
        """Build a fresh ZeRO-1 optimizer from a prepared parameter template."""

        optimizer_cls, defaults, groups, state_dict = (
            template.optimizer_cls,
            template.defaults,
            template.groups,
            template.state,
        )
        mapped_groups = map_param_groups(groups, self._prepared_objects, self._trainable_parameter_ids)
        mapped_ids = {id(parameter) for group in mapped_groups for parameter in group["params"]}
        zero1 = optimization.parallel.zero1_options()
        validate_optimizer(optimizer_cls, defaults, mapped_groups, optimization, use_master)
        defaults = dict(defaults)
        resolved = backend_options(optimization.optimizer.backend)
        defaults.update(resolved)
        for group in mapped_groups:
            group.update(resolved)

        owner_model_ids = {
            self._parameter_model_ids.get(id(parameter)) for group in groups for parameter in group["params"]
        }
        owner_model_ids.discard(None)
        expected_ids = set().union(*(self._model_parameter_ids[model_id] for model_id in owner_model_ids))
        if mapped_ids != expected_ids:
            missing = len(expected_ids - mapped_ids)
            extra = len(mapped_ids - expected_ids)
            raise ValueError(
                f"optimizer parameter coverage must be complete and unique (missing={missing}, extra={extra})"
            )
        if mapped_ids & self._optimizer_parameter_ids:
            raise ValueError("a trainable parameter cannot belong to more than one prepared optimizer")
        if self.zero1_engine is None:
            raise RuntimeError("ZeRO-1 optimizer preparation requires a ZeRO-1 model prepared by this runtime")

        if use_master:
            prepared = MasterWeightZeroRedundancyOptimizer(
                mapped_groups,
                optimizer_class=_configured_master_optimizer(torch.float32),
                process_group=CommContext().get_group(ParallelMode.DATA_PARALLEL),
                parameters_as_bucket_view=zero1.parameter_sync == "native_bucket_view",
                litegen_bucket_sync=zero1.parameter_sync == "bucketed",
                litegen_bucket_size_mb=zero1.bucket_size_mb,
                **defaults,
            )
        else:
            prepared = LiteGenZeroRedundancyOptimizer(
                mapped_groups,
                optimizer_class=optimizer_cls,
                process_group=CommContext().get_group(ParallelMode.DATA_PARALLEL),
                parameters_as_bucket_view=zero1.parameter_sync == "native_bucket_view",
                litegen_bucket_sync=zero1.parameter_sync == "bucketed",
                litegen_bucket_size_mb=zero1.bucket_size_mb,
                **defaults,
            )

        if state_dict is not None and state_dict["state"]:
            if use_master:
                load_zero1_master_state(prepared, groups, mapped_groups, state_dict)
            else:
                prepared.load_state_dict(state_dict)

        # ``_sync_params`` needs the full model/master relation: the local
        # optimizer only retains the mapping for its own shard.
        local_optimizer = prepared.optim
        prepared._litegen_model_for_master = getattr(local_optimizer, "_model_for_master", None)
        prepared._litegen_master_by_id = getattr(local_optimizer, "_master_by_id", None)
        # Keep exposed and local group attributes synchronized before the
        # engine partitions, so scheduler and introspection see the resolved
        # hyperparameters immediately after prepare().
        prepared._sync_param_groups(local_optimizer.param_groups, prepared.param_groups)
        apply_backend(prepared, optimization.optimizer.backend)
        self.zero1_engine.bind_optimizer(prepared)

        self._optimizer_parameter_ids.update(mapped_ids)
        warnings.warn(
            "prepare() returned a new optimizer; bind schedulers to the returned optimizer",
            UserWarning,
            stacklevel=3,
        )
        return prepared

    def _register_optimizer(self, optimizer):
        """Register an existing optimizer, rebinding parameters and state devices.

        The normal path is a pure registration.  A model transformation that
        necessarily replaces ``Parameter`` objects (for example, materializing
        a meta module) gets an in-place parameter/state rebind so the original
        optimizer remains usable without constructing a new optimizer.  State
        tensors follow the prepared parameter device when model preparation
        moves a CPU model to CUDA.
        """

        old_groups = list(optimizer.param_groups)
        mapped_groups = []
        parameter_map = {}
        changed = False
        for group in optimizer.param_groups:
            mapped_parameters = []
            for parameter in group.get("params", ()):
                mapped = self._prepared_objects.get(id(parameter))
                if mapped is None:
                    raise ValueError("optimizer parameter is not owned by a prepared model; prepare the model first")
                if getattr(mapped, "is_meta", False):
                    raise ValueError("optimizer contains a meta parameter; prepare the model first")
                changed = changed or mapped is not parameter
                parameter_map[id(parameter)] = mapped
                mapped_parameters.append(mapped)
            new_group = dict(group)
            new_group["params"] = mapped_parameters
            mapped_groups.append(new_group)

        # Keep the optimizer identity while rebinding parameters replaced by
        # model preparation and moving initialized state to their devices.
        remapped_state = defaultdict(dict)
        state_changed = False
        for parameter, state in optimizer.state.items():
            prepared = parameter_map.get(id(parameter), parameter)
            remapped_state[prepared] = {
                key: (
                    value.to(device=prepared.device)
                    if torch.is_tensor(value) and value.device != prepared.device
                    else value
                )
                for key, value in state.items()
            }
            state_changed = state_changed or any(
                torch.is_tensor(value) and value.device != prepared.device for value in state.values()
            )
        if not changed and not state_changed:
            return optimizer
        for old_group, new_group in zip(old_groups, mapped_groups):
            old_group.clear()
            old_group.update(new_group)
        optimizer.state = remapped_state
        return optimizer

    def _prepare_dataset(self, dataset):
        if isinstance(dataset, IterableDataset):
            world_size = (
                1 if not CommContext().is_initialized() else CommContext().get_world_size(ParallelMode.DATA_PARALLEL)
            )
            return DataLoader(
                dataset,
                batch_size=max(1, self.global_batch_size // world_size),
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
        if not CommContext().is_initialized():
            return DataLoader(
                dataset,
                batch_size=self.global_batch_size,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=getattr(dataset, "collate_fn", None),
            )
        return self._initialize_dataset(dataset)

    def prepare(self, *objects, profile="general"):
        """Prepare application objects for the LiteGen runtime.

        Models are transformed and wrapped before dependent optimizers are
        registered.  FSDP2 and ZeRO-1 optimizers are rebuilt against the
        prepared parameters; ordinary and DDP optimizers are retained as
        supplied.  A dataset is converted to a LiteGen data loader; an existing
        ``DataLoader`` is returned unchanged.  Results are returned in the
        same order as the inputs, as one object for a single input or as a
        tuple for multiple inputs.

        Supported inputs are ``torch.nn.Module``,
        ``torch.optim.Optimizer``, ``torch.utils.data.Dataset``,
        ``torch.utils.data.DataLoader``, and iterable datasets.  Callables are
        intentionally not compiled or otherwise transformed implicitly.

        Args:
            *objects: Objects to prepare.  Optimizers must reference
                parameters owned by one of the models in this call or in an
                earlier call to ``prepare``.
            profile (str, optional): Name of an optimization profile defined
                in ``config.optimization.profiles``.  The default ``"general"``
                selects the base ``config.optimization``.  A selected ``zero1``
                profile recreates the optimizer and restores any state
                already present in its state dict.

        Returns:
            The prepared objects in input order.  Model and optimizer objects
            may be distributed wrappers while ordinary CPU/single-process
            models and existing data loaders retain their identity.

        Raises:
            RuntimeError: If the runtime has been shut down.
            TypeError: If an input type or ``profile`` is unsupported.
            ValueError: If an object is prepared twice, an optimizer references
                an unprepared model, or model and optimizer profiles conflict.
        """
        self._ensure_open()
        if not objects:
            raise ValueError("prepare() requires at least one object")
        selected_optimization = self.optimization_config.resolve_profile(profile)
        kinds = [self._classify(obj) for obj in objects]
        for obj, kind in zip(objects, kinds):
            if kind is None:
                raise TypeError(
                    f"prepare() does not support {type(obj).__module__}.{type(obj).__qualname__}; "
                    "callable objects are not compiled automatically"
                )
            if id(obj) in self._prepared_objects:
                raise ValueError(f"object {type(obj).__name__} was prepared more than once")
        strategy = selected_optimization.parallel.strategy
        if strategy in {"fsdp2", "hsdp"}:
            if strategy == "hsdp" and self.ema_cfg.enable:
                raise NotImplementedError("HSDP EMA is not implemented yet")
            if selected_optimization.memory.activation_offload:
                raise NotImplementedError("FSDP2 activation offload is not implemented yet")
            if selected_optimization.compile.enabled:
                raise NotImplementedError("FSDP2 compile is not implemented yet")
        selected_parallel_plan = self._resolve_parallel_plan(selected_optimization, profile)
        if strategy == "zero2":
            raise NotImplementedError(f"parallel strategy '{strategy}' is not implemented yet")
        if strategy in {"fsdp2", "hsdp"}:
            context = CommContext()
            if self.device.type != "cuda" or not context.is_initialized():
                raise NotImplementedError(f"{strategy} requires a CUDA distributed runtime")
            if context.get_world_size(ParallelMode.DATA_PARALLEL) < 2:
                raise ValueError(f"{strategy} requires data parallel world size >= 2")
            if strategy == "hsdp" and selected_parallel_plan is not None and selected_parallel_plan.mesh_shape[0] < 2:
                raise ValueError("hsdp requires at least two nodes")
        if strategy == "zero1":
            context = CommContext()
            if not context.is_initialized():
                raise NotImplementedError("zero1 requires a CUDA distributed runtime")
            LiteGenZero1Engine.validate_process_group(context.get_group(ParallelMode.DATA_PARALLEL))
            if context.get_world_size(ParallelMode.DATA_PARALLEL) < 2:
                raise ValueError("zero1 requires data parallel world size >= 2")

        optimizer_optimizations = {}
        optimizer_templates = {}
        source_trainable_parameter_ids = set(self._trainable_parameter_ids)
        for source_id, prepared in self._prepared_objects.items():
            if id(prepared) in self._trainable_parameter_ids:
                source_trainable_parameter_ids.add(source_id)
        for obj, kind in zip(objects, kinds):
            if kind == "model":
                source_trainable_parameter_ids.update(
                    id(parameter) for parameter in obj.parameters() if parameter.requires_grad
                )
        has_model_in_call = any(kind == "model" for kind in kinds)
        for obj, kind in zip(objects, kinds):
            if kind != "optimizer":
                continue
            explicit_optimization = selected_optimization if profile != "general" or has_model_in_call else None
            optimization = self._optimization_for_optimizer(obj, explicit_optimization)
            optimizer_optimizations[id(obj)] = optimization
            strategy = optimization.parallel.strategy
            if strategy in {"zero1", "fsdp2", "hsdp"}:
                if type(obj) not in (torch.optim.Adam, torch.optim.AdamW):
                    raise ValueError("only torch.optim.Adam and torch.optim.AdamW are supported")
            if strategy in {"fsdp2", "hsdp"}:
                for group in obj.param_groups:
                    for parameter in group.get("params", ()):
                        if id(parameter) not in source_trainable_parameter_ids:
                            raise ValueError(
                                "optimizer parameter is not owned by a trainable model in this prepare call"
                            )
                optimizer_templates[id(obj)] = capture_optimizer(obj)
            elif strategy == "zero1":
                optimizer_templates[id(obj)] = capture_optimizer(obj)
            elif not backend_matches(obj, optimization.optimizer.backend):
                optimizer_templates[id(obj)] = capture_optimizer(obj)

        results = [None] * len(objects)
        for index, (obj, kind) in enumerate(zip(objects, kinds)):
            if kind != "model":
                continue
            create_ema = self.model is None and self.model_ema is None and self.ema_cfg.enable
            initial_state = None
            apply_initial_state = bool(self.init_from and not self._init_loaded)
            if apply_initial_state:
                rank = CommContext().get_global_rank() if CommContext().is_initialized() else 0
                if rank == 0:
                    initial_state = load_full_state(self.init_from)
            prepared, ema_source = self._prepare_model(
                obj,
                selected_optimization,
                parallel_plan=selected_parallel_plan,
                create_ema=create_ema,
                initial_state=initial_state,
                apply_initial_state=apply_initial_state,
            )
            if apply_initial_state:
                self._init_loaded = True
            self._prepared_objects[id(obj)] = prepared
            self._prepared_objects[id(prepared)] = prepared
            self._object_optimization[id(obj)] = selected_optimization
            self._object_optimization[id(prepared)] = selected_optimization
            if selected_parallel_plan is not None:
                self._object_parallel_plans[id(obj)] = selected_parallel_plan
                self._object_parallel_plans[id(prepared)] = selected_parallel_plan
            self.models.append(prepared)
            model_parameter_ids = set()
            for parameter in obj.parameters():
                prepared_parameter = self._prepared_objects.get(id(parameter), parameter)
                self._parameter_model_ids[id(parameter)] = id(obj)
                self._parameter_model_ids[id(prepared_parameter)] = id(obj)
                self._object_optimization[id(parameter)] = selected_optimization
                self._object_optimization[id(prepared_parameter)] = selected_optimization
                if prepared_parameter.requires_grad:
                    model_parameter_ids.add(id(prepared_parameter))
                    self._trainable_parameter_ids.add(id(prepared_parameter))
            self._model_parameter_ids[id(obj)] = model_parameter_ids
            if self.model is None and any(parameter.requires_grad for parameter in prepared.parameters()):
                self.model = prepared
                self._trainable_optimization = selected_optimization
                self._ema_requires_full_params = selected_optimization.parallel.strategy == "fsdp1"
                if self.ema_cfg.enable and self.model_ema is None:
                    if ema_source is None and selected_optimization.parallel.strategy not in {"fsdp2", "hsdp"}:
                        raise RuntimeError("failed to create the unwrapped EMA model source")
                    self.model_ema = self.setup_ema_model(ema_source, selected_optimization)
                    if isinstance(self.model_ema, nn.Module):
                        self.model_ema.requires_grad_(False)
                        self.model_ema.eval()
                    self.update_ema(decay=0)
            results[index] = prepared
        for index, (obj, kind) in enumerate(zip(objects, kinds)):
            if kind == "data_loader":
                prepared = obj
            elif kind == "dataset":
                prepared = self._prepare_dataset(obj)
            else:
                continue
            self._prepared_objects[id(obj)] = prepared
            self._prepared_objects[id(prepared)] = prepared
            results[index] = prepared
        for index, (obj, kind) in enumerate(zip(objects, kinds)):
            if kind != "optimizer":
                continue
            optimization = optimizer_optimizations[id(obj)]
            use_master = resolve_master_weights(
                [
                    self._prepared_objects.get(id(parameter), parameter)
                    for group in obj.param_groups
                    for parameter in group["params"]
                ],
                optimization,
            )
            if optimization.parallel.strategy in {"fsdp2", "hsdp"}:
                prepared = prepare_fsdp2_optimizer(
                    optimizer_templates[id(obj)],
                    optimization,
                    use_master,
                    self._prepared_objects,
                    self._trainable_parameter_ids,
                )
            elif optimization.parallel.strategy == "zero1":
                prepared = self._prepare_zero1_optimizer(optimizer_templates[id(obj)], optimization, use_master)
            elif id(obj) in optimizer_templates:
                prepared = prepare_rebuilt_optimizer(
                    optimizer_templates[id(obj)], optimization, self._prepared_objects, self._trainable_parameter_ids
                )
            else:
                prepared = self._register_optimizer(obj)
            # Registered sources keep torch's own fused/foreach resolution under
            # the default single_tensor backend (DDP parity depends on it);
            # sharded strategies and rebuilt optimizers pin the resolved flags.
            pins_backend = (
                optimization.optimizer.backend != "single_tensor"
                or optimization.parallel.strategy in {"zero1", "fsdp2", "hsdp"}
                or id(obj) in optimizer_templates
            )
            if pins_backend:
                apply_backend(prepared, optimization.optimizer.backend)
            if optimization.parallel.strategy != "zero1" and pins_backend:
                prepared.register_load_state_dict_post_hook(
                    lambda optimizer, backend=optimization.optimizer.backend: apply_backend(optimizer, backend)
                )
            self._prepared_objects[id(obj)] = prepared
            self._prepared_objects[id(prepared)] = prepared
            self._object_optimization[id(obj)] = optimization
            self._object_optimization[id(prepared)] = optimization
            self.optimizers.append(prepared)
            if self.optimizer is None:
                self.optimizer = prepared
            results[index] = prepared

        if self.resume_from and self.model is not None and not self._resume_model_loaded:
            self.load(self.model, self.resume_from)
            self._resume_model_loaded = True
        if self.resume_from and self.optimizer is not None and not self._resume_optimizer_loaded:
            self.load_optimizer_state(self.optimizer)
            self._resume_optimizer_loaded = True

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return results[0] if len(results) == 1 else tuple(results)

    def register(self, *objects):
        """Validate and track application-owned state objects.

        Registration uses a structural protocol: every object must expose
        callable ``state_dict()`` and ``load_state_dict(...)`` methods.  This
        accommodates schedulers and user-defined loop state without requiring
        a LiteGen-specific base class.  The current interface records the
        registration and rejects duplicates; it does not persist or restore
        the registered state.

        Args:
            *objects: Stateful application objects to register.

        Raises:
            RuntimeError: If the runtime has been shut down.
            TypeError: If an object does not implement the state protocol.
            ValueError: If no objects are supplied or an object is registered
                more than once.
        """
        self._ensure_open()
        if not objects:
            raise ValueError("register() requires at least one object")
        for obj in objects:
            if id(obj) in self._registered_objects:
                raise ValueError(f"object {type(obj).__name__} is already registered")
            if not self._state_protocol(obj):
                raise TypeError(f"registered object {type(obj).__name__} must provide state_dict()/load_state_dict()")
            self._registered_objects.append(id(obj))

    def register_fsdp_forward_methods(self, model, method_names):
        """Register top-level custom forward methods on a prepared FSDP2 model.

        Call this on every rank with the same method names after ``prepare``
        and before invoking methods such as ``encode``. Registration only
        installs model hooks; parameters and optimizer state are unchanged.
        Repeating a registration does not install the hooks again.
        """
        self._ensure_open()
        prepared = self._prepared_objects.get(id(model))
        if prepared is None or not any(prepared is candidate for candidate in self.models):
            raise ValueError("register_fsdp_forward_methods expects a prepared model")
        from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method

        optimization = self._object_optimization[id(prepared)]
        if optimization.parallel.strategy != "fsdp2" or not isinstance(prepared, FSDPModule):
            raise ValueError("register_fsdp_forward_methods requires an FSDP2 model")
        if not isinstance(method_names, (list, tuple)) or not all(isinstance(name, str) for name in method_names):
            raise TypeError("method_names must be a list/tuple of strings")
        if not method_names or any(not name or name.startswith("_") or name == "forward" for name in method_names):
            raise ValueError("method_names must contain public method names other than forward")
        names = tuple(sorted(set(method_names)))
        for name in names:
            if not callable(getattr(prepared, name, None)):
                raise ValueError(f"prepared model has no callable method {name!r}")
        registered = set(getattr(prepared, "_litegen_registered_forward_methods", ()))
        guarded = set(getattr(prepared, "_litegen_guarded_forward_methods", ()))
        for name in names:
            if name not in registered:
                register_fsdp_forward_method(prepared, name)
                registered.add(name)
            if name not in guarded:
                registered_method = getattr(prepared, name)

                @functools.wraps(registered_method)
                def guarded_method(*args, _registered_method=registered_method, **kwargs):
                    try:
                        return _registered_method(*args, **kwargs)
                    except BaseException as error:
                        try:
                            # PyTorch's registered custom-forward wrapper does
                            # not run _post_forward when the user method raises.
                            # Complete that transition explicitly so parameters
                            # are resharded and the root iteration state returns
                            # to IDLE. ``reset_iter_state`` is not part of the
                            # FSDPModule API in current torch releases.
                            fsdp_state = prepared._get_fsdp_state()
                            if getattr(fsdp_state._training_state, "name", None) != "IDLE":
                                fsdp_state._post_forward(prepared, args, None)
                        except BaseException as cleanup_error:
                            raise error from cleanup_error
                        raise

                setattr(prepared, name, guarded_method)
                guarded.add(name)
        prepared._litegen_registered_forward_methods = tuple(sorted(registered))
        prepared._litegen_guarded_forward_methods = tuple(sorted(guarded))
        return prepared

    def clip_grad_norm_(self, parameters, max_norm):
        """Reduce when needed, then clip the gradients the optimizer consumes.

        Under ZeRO-1 the gradients still attached to model parameters are
        un-reduced local values, so ``torch.nn.utils.clip_grad_norm_`` on them
        would compute the wrong norm.  This routes through the ZeRO-1 engine,
        which first ensures the reduce-scatter has completed and then scales
        the owned flat gradients the optimizer actually reads.

        FSDP2 keeps gradients in the parameter dtype, and
        ``torch.nn.utils.clip_grad_norm_`` accumulates the squared norms in
        that dtype, so a bf16 model overestimates the global norm and clips
        harder than asked.  Sharded gradients are routed through an fp32
        accumulation instead.

        Args:
            parameters: Complete prepared-model parameter iterable. ZeRO-1
                validates it against the engine layout before clipping.
            max_norm (float): Maximum allowed gradient norm.

        Returns:
            The total gradient norm before clipping.
        """
        self._ensure_open()
        if self.zero1_engine is not None:
            parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
            supplied = {id(parameter) for parameter in parameters if parameter.requires_grad}
            if supplied != self.zero1_engine._managed_model_ids:
                raise RuntimeError(
                    "LiteGen ZeRO-1 gradient clipping requires the complete prepared "
                    "model parameter set; pass model.parameters()"
                )
            return self.zero1_engine.clip_grad_norm(max_norm)
        parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
        if has_sharded_grads(parameters):
            return clip_sharded_grad_norm_(parameters, max_norm)
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def load(self, model, path):
        """Load model-only weights into a model prepared by LiteGen.

        The checkpoint must be a tensor-only flat state dict or a mapping
        containing one nested ``state_dict``, ``model``, or ``weights``
        mapping.  No optimizer, data-loader, RNG, EMA, step, or other
        application state is restored.

        Args:
            model: The exact model object returned by ``prepare`` (or its
                original object identity).
            path (str or os.PathLike): Path to a PyTorch weights file.

        Raises:
            RuntimeError: If the runtime has been shut down.
            ValueError: If ``model`` was not prepared or the weights are
                incompatible with it.
        """
        self._ensure_open()
        prepared = self._prepared_objects.get(id(model))
        if prepared is None or not isinstance(prepared, nn.Module):
            raise ValueError("gen.load() expects a model already prepared by LiteGen")
        rank = CommContext().get_global_rank() if CommContext().is_initialized() else 0
        state = load_full_state(path) if rank == 0 else None
        set_full_model_state(
            prepared,
            state,
            comm_context=CommContext() if CommContext().is_initialized() else None,
        )

    def shutdown(self):
        """Release LiteGen-owned resources and make the runtime unusable.

        The operation destroys LiteGen's communication context when one was
        created, clears prepared and registered object bookkeeping, and
        releases cached CUDA memory.  It is idempotent, so calling it more than
        once is safe.
        """
        if self._closed:
            return
        try:
            context = CommContext()
            if context.is_initialized():
                context.destroy()
        finally:
            self._closed = True
            self._prepared_objects.clear()
            self._trainable_parameter_ids.clear()
            self._optimizer_parameter_ids.clear()
            self._parameter_model_ids.clear()
            self._model_parameter_ids.clear()
            self._object_optimization.clear()
            self._object_parallel_plans.clear()
            self._parallel_plans.clear()
            self._registered_objects.clear()
            self.models.clear()
            self.optimizers.clear()
            self.zero1_engine = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()


def initialize(config: MainConfig) -> LiteGen:
    """Create and return the single LiteGen runtime instance for ``config``.

    This module-level factory is the recommended entry point for the explicit
    lifecycle API.  The returned object exposes ``prepare``, ``register``,
    ``load``, and ``shutdown``; no second or legacy runtime class is created.

    Args:
        config: A validated :class:`~litegen.utils.config.MainConfig`,
            typically loaded from YAML with ``MainConfig.load_yaml``.

    Raises:
        TypeError: If ``config`` is not a :class:`MainConfig` instance.

    Returns:
        A newly initialized :class:`LiteGen` instance.
    """
    return LiteGen(config)
