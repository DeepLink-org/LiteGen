"""Configuration models and utilities for LiteGen.

The configuration keeps algorithm settings separate from the runtime
environment and the performance-oriented optimization settings.  Training
scripts may still add their own fields to :class:`MainConfig`.
"""

import copy
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

if TYPE_CHECKING:  # pragma: no cover - imported for type hints only
    from omegaconf import DictConfig


def _deep_merge(base: dict, patch: Mapping) -> dict:
    """Merge a named profile patch into the general optimization config."""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


class Config(BaseModel):
    """Base configuration with recursive support for user-defined fields."""

    model_config = ConfigDict(frozen=False, extra="allow")

    @model_validator(mode="after")
    def _convert_extra_fields(self) -> "Config":
        """Convert dictionaries stored in extra fields to ``Config`` objects."""
        if self.model_extra:
            for key, value in self.model_extra.items():
                setattr(self, key, self._wrap_extra_value(value))
        return self

    @classmethod
    def _wrap_extra_value(cls, value: Any) -> Any:
        """Recursively convert string-keyed dictionaries to ``Config``."""
        if isinstance(value, Config):
            return value
        if isinstance(value, dict):
            if all(isinstance(key, str) for key in value):
                return Config.from_dict(value)
            return {key: cls._wrap_extra_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._wrap_extra_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._wrap_extra_value(item) for item in value)
        return value

    @classmethod
    def load_yaml(cls, file_path: Optional[str] = None) -> "Config":
        """Load and validate a YAML configuration file."""
        if file_path is None:
            return cls()
        with open(file_path, "r", encoding="utf-8") as handle:
            yaml_content = yaml.safe_load(handle)
        return cls.from_dict(yaml_content or {})

    def get(self, name: str, default: Any = None) -> Any:
        """Get a declared or extra field with a default value."""
        if name in self:
            return getattr(self, name)
        return default

    def __getitem__(self, key: str) -> Any:
        if key not in self:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in type(self).model_fields:
            return True
        return bool(self.model_extra) and key in self.model_extra

    @classmethod
    def from_omegaconf(cls, om_cfg: "DictConfig") -> "Config":
        """Create a config from an OmegaConf ``DictConfig``."""
        try:
            from omegaconf import OmegaConf
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Config.from_omegaconf requires the optional 'omegaconf' package. "
                "Install it with `pip install omegaconf` (or `uv add omegaconf`)."
            ) from exc
        return cls.from_dict(OmegaConf.to_container(om_cfg, resolve=True))

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Create and validate a config from a standard dictionary."""
        try:
            return cls.model_validate(data)
        except ValidationError as error:
            error_messages = []
            for item in error.errors():
                field_path = ".".join(map(str, item["loc"]))
                error_messages.append(f"  - field '{field_path}': {item['msg']}")
            message = "Error to load config, found the following problems:\n" + "\n".join(error_messages)
            raise ValueError(message + "\nPlease check your configuration.") from error

    def to_dict(self) -> dict:
        """Recursively convert this config to a dictionary."""
        return self.model_dump()

    def to_yaml(self) -> str:
        """Serialize this config to YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: str, format: Literal["yaml", "json"] = "yaml") -> None:
        """Save this config to YAML or JSON."""
        if format == "yaml":
            content = self.to_yaml()
        elif format == "json":
            content = self.model_dump_json(indent=2)
        else:
            raise ValueError(f"Unsupported config format: {format!r}. Expected 'yaml' or 'json'.")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)


class _FrameworkSection(Config):
    """A section whose fields LiteGen defines, so an unknown key is an error.

    Workload-defined fields belong at the top level of :class:`MainConfig` or
    in sections of the workload's own; inside LiteGen's sections an unknown
    key is a misspelled or outdated option that would otherwise be ignored.
    """

    model_config = ConfigDict(frozen=False, extra="forbid")


class FSDP2Config(_FrameworkSection):
    """FSDP2-specific model sharding options.

    ``exclude_paths`` keeps the parameters of the named modules out of every
    sharding unit, including the implicit root unit, so they stay ordinary
    replicated parameters. Excluding a module trades the memory a shard would
    save for the all-gather its forward would otherwise cost on every
    microbatch. FSDP2 also stops reducing the gradients of excluded
    parameters, so an excluded module must be frozen; sharding decides nothing
    on its own about which modules are frozen.

    ``root_reshard_after_forward`` and ``last_unit_reshard_after_forward``
    override ``reshard_after_forward`` for the root unit and for the unit that
    runs last, respectively. Both are needed again immediately once backward
    starts, so resharding them at the end of forward buys little and costs one
    more all-gather. FSDP2 already applies that reasoning to the root on its
    own whenever ``reshard_after_forward`` is left unset, so
    ``root_reshard_after_forward`` only matters once ``reshard_after_forward``
    carries an explicit value; no such default exists for the last unit. The
    last unit is the one appearing last in model traversal order, which follows
    registration rather than the lexicographic order of the planned paths.
    Leaving them unset applies the same value everywhere.
    """

    reshard_after_forward: Optional[bool] = None
    root_reshard_after_forward: Optional[bool] = None
    last_unit_reshard_after_forward: Optional[bool] = None
    wrap_strategy: Literal["manual", "repeated", "size_based", "class_based"] = "repeated"
    wrap_paths: tuple[str, ...] = ()
    wrap_class_names: tuple[str, ...] = ()
    exclude_paths: tuple[str, ...] = ()
    min_num_params: int = Field(default=1, ge=1)
    allow_empty_param_unit_sharding: bool = False


class Zero1Config(_FrameworkSection):
    """ZeRO-1 communication and gradient-buffer options."""

    bucket_size_mb: int = Field(default=64, ge=1)
    parameter_sync: Literal["bucketed", "native", "native_bucket_view"] = "bucketed"
    # Learn a stable accumulation window, then overlap its final backward.
    # Requires a static graph; variable windows can use explicit engine control.
    overlap_comm: bool = True
    # Release the model-dtype gradient partition after casting to FP32.
    release_grad_buffer: bool = True
    normalize_parameter_layout: bool = False


class ParallelConfig(_FrameworkSection):
    """Model parallel strategy and process-mesh dimensions."""

    strategy: Literal["ddp", "zero1", "zero2", "hsdp", "fsdp1", "fsdp2"] = "ddp"
    fsdp2: Optional[FSDP2Config] = None
    zero1: Optional[Zero1Config] = None
    tp_size: int = Field(default=1, ge=1)
    sp_size: int = Field(default=1, ge=1)
    cp_size: int = Field(default=1, ge=1)
    pp_size: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_strategy_specific_config(self) -> "ParallelConfig":
        if self.strategy == "zero1":
            unsupported = [
                f"{name}={getattr(self, name)}"
                for name in ("tp_size", "sp_size", "cp_size", "pp_size")
                if getattr(self, name) != 1
            ]
            if unsupported:
                raise ValueError(
                    "ZeRO-1 supports pure data parallelism only; tp_size, sp_size, "
                    "cp_size, and pp_size must all be 1 (got " + ", ".join(unsupported) + ")"
                )
        if self.strategy not in {"fsdp2", "hsdp"} and self.fsdp2 is not None:
            raise ValueError("parallel.fsdp2 can only be configured when parallel.strategy is 'fsdp2' or 'hsdp'")
        if self.strategy != "zero1" and self.zero1 is not None:
            raise ValueError("parallel.zero1 can only be configured when parallel.strategy is 'zero1'")
        return self

    def zero1_options(self) -> "Zero1Config":
        """Return the effective ZeRO-1 options, including omitted defaults."""

        return self.zero1 or Zero1Config()


class FSDP2MixedPrecisionConfig(_FrameworkSection):
    """FSDP2 ``MixedPrecisionPolicy`` fields, with torch's own defaults.

    ``param_dtype`` is the dtype a sharded parameter is all-gathered into, and
    therefore the dtype of forward and backward computation; ``None`` computes
    in the dtype the parameter is stored in. ``reduce_dtype`` is the dtype of
    the gradient reduce-scatter; ``None`` reduces in the gradient's own dtype.
    Gradients are stored in the parameter's storage dtype either way.
    ``output_dtype`` casts the floating-point outputs of every shard unit, and
    ``cast_forward_inputs`` casts their floating-point inputs to
    ``param_dtype`` (only while ``param_dtype`` is set). One policy is shared
    by every shard unit of a model. Parameters excluded from sharding are not
    all-gathered and keep computing in their stored dtype.

    Only FSDP2 and HSDP apply these fields; FSDP1 reads ``param_dtype`` and
    ``reduce_dtype`` into its ``MixedPrecision``. DDP, ZeRO-1 and single-device
    runs compute in the stored dtype, and ZeRO-1 reduces gradients in it; a
    workload wanting reduced-precision compute there uses ``torch.autocast``.
    """

    param_dtype: Optional[Literal["fp32", "bf16", "fp16"]] = None
    reduce_dtype: Optional[Literal["fp32", "bf16", "fp16"]] = None
    output_dtype: Optional[Literal["fp32", "bf16", "fp16"]] = None
    cast_forward_inputs: bool = True


class PrecisionConfig(_FrameworkSection):
    """Numerical precision of model storage and computation.

    ``prepare`` moves a model to the configured device and otherwise hands it
    to the parallel strategy exactly as supplied, so the dtype of every
    parameter and buffer is the caller's declaration. A workload that wants
    different precisions in different submodules converts them before calling
    ``prepare``.

    ``cast_model`` opts into a storage conversion for callers that would
    rather not write it themselves: when set, every floating-point parameter
    and buffer outside the excluded subtrees is converted to that dtype. It is
    deliberately coarse -- one dtype for the whole model, minus an exclusion
    list -- because the workload, not LiteGen, owns per-module precision.
    ``cast_exclude_paths`` names the subtrees the conversion skips. It is
    independent of ``parallel.fsdp2.exclude_paths``, which only decides what
    is sharded.

    ``fsdp2_mixed`` holds the FSDP2 compute and reduction precision.

    ``allow_tf32`` sets ``torch.backends.cuda.matmul.allow_tf32`` for the whole
    process when LiteGen is initialized, to either value. Being process-wide,
    it is read from the general profile only.
    """

    cast_model: Optional[Literal["fp32", "bf16", "fp16"]] = None
    cast_exclude_paths: tuple[str, ...] = ()
    fsdp2_mixed: FSDP2MixedPrecisionConfig = Field(default_factory=FSDP2MixedPrecisionConfig)
    allow_tf32: bool = True


class OptimizerConfig(_FrameworkSection):
    """Optimizer execution and master precision, shared by parallel strategies.

    ``fp32_master_weights`` keeps an FP32 master copy of the parameters, with
    FP32 AdamW moments, under ZeRO-1, FSDP2 and HSDP. Whether one is built
    follows the dtype the optimizer's parameters are stored in after
    ``prepare``: a master copy is built for every parameter when any of them
    is bf16 or fp16, and none is built when all are FP32, since an FP32
    parameter already is its own master copy; the runtime warns in that case.
    FSDP2 and HSDP master weights require ``backend='single_tensor'``.
    """

    fp32_master_weights: bool = False
    backend: Literal["single_tensor", "foreach", "fused"] = "single_tensor"


class CompileConfig(_FrameworkSection):
    """Compilation options for model-related functions."""

    enabled: bool = False
    mode: str = "default"
    dynamic: bool = False


class ActivationCheckpointConfig(_FrameworkSection):
    """Activation checkpointing options.

    ``target_paths`` names the modules to checkpoint directly. Checkpointing is
    routinely applied at a finer granularity than sharding — attention, MLP and
    norm submodules inside a decoder layer that is itself one sharding unit —
    so the targets are independent of the FSDP2 wrapping units. When it is
    empty the targets are derived from the sharding units through
    ``selective_ratio``.
    """

    enabled: bool = False
    selective_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    target_paths: tuple[str, ...] = ()


class MemoryConfig(_FrameworkSection):
    """Activation memory optimization options."""

    activation_checkpoint: ActivationCheckpointConfig = Field(default_factory=ActivationCheckpointConfig)
    activation_offload: bool = False


class KernelConfig(_FrameworkSection):
    """Fused implementation options."""

    fused_layernorm: bool = False


class OptimizationProfileConfig(_FrameworkSection):
    """A named, partial optimization configuration.

    Omitted sections inherit the general :class:`OptimizationConfig` when a
    profile is selected by ``prepare(profile=...)``.
    """

    parallel: Optional[ParallelConfig] = None
    precision: Optional[PrecisionConfig] = None
    optimizer: Optional[OptimizerConfig] = None
    compile: Optional[CompileConfig] = None
    memory: Optional[MemoryConfig] = None
    kernels: Optional[KernelConfig] = None


class OptimizationConfig(_FrameworkSection):
    """Performance-oriented configuration and named optimization profiles."""

    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    precision: PrecisionConfig = Field(default_factory=PrecisionConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    compile: CompileConfig = Field(default_factory=CompileConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    kernels: KernelConfig = Field(default_factory=KernelConfig)
    profiles: dict[str, OptimizationProfileConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_legacy_strategies(self) -> "OptimizationConfig":
        if "general" in self.profiles:
            raise ValueError("optimization.profiles name 'general' is reserved for the base optimization config")
        return self

    def resolve_profile(self, profile: str = "general") -> "OptimizationConfig":
        """Return an independent config with explicitly set profile fields merged.

        ``general`` selects the base settings. Named profiles inherit omitted
        fields, including fields within nested sections, from those settings.
        The returned config has no named profiles.
        """
        general_data = self.model_dump(mode="python", exclude={"profiles"})
        if profile == "general":
            return OptimizationConfig.from_dict(general_data)
        if not isinstance(profile, str):
            raise TypeError("profile must be a profile name string")
        try:
            selected = self.profiles[profile]
        except KeyError as exc:
            available = ", ".join(sorted(self.profiles)) or "<none>"
            raise ValueError(f"unknown optimization profile {profile!r}; available profiles: {available}") from exc
        patch = selected.model_dump(mode="python", exclude_unset=True)
        return OptimizationConfig.from_dict(_deep_merge(general_data, patch))


class DistributedConfig(_FrameworkSection):
    """Distributed process-group initialization settings."""

    backend: Optional[str] = None
    dist_url: str = "env://"
    dist_timeout: int = Field(default=1800, gt=0)


class RuntimeConfig(_FrameworkSection):
    """Hardware and process runtime settings."""

    device: Optional[str] = None
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)

    @model_validator(mode="after")
    def setup_device_and_backend_defaults(self) -> "RuntimeConfig":
        """Select a matching device and communication backend when omitted."""
        if self.device is None and self.distributed.backend is None:
            if torch.cuda.is_available():
                self.device = "cuda"
                self.distributed.backend = "nccl"
            else:
                npu = getattr(torch, "npu", None)
                if npu is not None and npu.is_available():
                    self.device = "npu"
                    self.distributed.backend = "hccl"
                else:
                    self.device = "cpu"
                    self.distributed.backend = "gloo"
        return self

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        device_type = value.split(":", 1)[0].lower()
        if device_type not in {"cpu", "cuda", "npu"}:
            raise ValueError("device must be one of 'cpu', 'cuda', or 'npu' (an optional index is allowed)")
        if ":" in value:
            device_index = value.split(":", 1)[1]
            if not device_index.isdigit():
                raise ValueError("device index must be a non-negative integer")
        return value


class EMAConfig(_FrameworkSection):
    """Exponential moving average model configuration."""

    enable: bool = False
    sharded: bool = True
    decay: float = Field(default=0.9999, ge=0.0, le=1.0)
    resume_from: Optional[str] = None


class MainConfig(Config):
    """Entry configuration for a LiteGen runtime."""

    # Experiment and checkpoint settings.
    exp_name: str = "default_exp"
    results_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    init_from: Optional[str] = None
    resume_from: Optional[str] = None
    auto_resume: bool = False

    # New runtime and optimization sections.
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)

    # Algorithm settings remain top-level for compatibility with training scripts.
    lr: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)

    # Training settings.
    global_seed: int = 0
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = False
    global_batch_size: int = Field(default=1, gt=0)
    max_steps: int = Field(default=1, gt=0)

    ema: EMAConfig = Field(default_factory=EMAConfig)

    @field_validator("runtime", "optimization", "ema", mode="before")
    @classmethod
    def _empty_section_to_default(cls, value: Any) -> Any:
        return {} if value is None else value

    @model_validator(mode="after")
    def setup_default_checkpoint_dir(self) -> "MainConfig":
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self.results_dir or os.path.join("results", self.exp_name)
        return self
