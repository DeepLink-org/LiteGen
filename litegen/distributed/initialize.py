"""Distributed runtime initialization."""

from litegen.utils.config import ParallelConfig

from .comm_context import CommContext
from .group_initializer import CommMode
from .parallel_plan import ParallelPlan


def initialize_distributed_env(
    backend=None,
    dist_url="env://",
    timeout=1800,
    *,
    device_type="cuda",
    parallel=None,
) -> ParallelPlan:
    """Initialize LiteGen's process groups and optional DeviceMesh.

    ``parallel`` is the single source of parallel configuration.  It is
    resolved into a :class:`ParallelPlan` after launcher topology is known;
    ``CommContext`` then consumes that plan without parsing user Config.
    """

    if parallel is None:
        parallel = ParallelConfig()
    if not isinstance(parallel, ParallelConfig):
        parallel = ParallelConfig.from_dict(dict(parallel))

    context = CommContext()
    try:
        context.init_distributed_env(
            backend=backend,
            dist_url=dist_url,
            timeout=timeout,
            device_type=device_type,
        )
        plan = ParallelPlan.from_config(
            parallel,
            device_type=device_type,
            backend=backend,
            world_size=context.get_world_size(CommMode.GLOBAL),
            local_world_size=context.get_local_world_size(),
        )
        context.init_groups(plan)
        context.init_device_mesh(plan)
        return plan
    except Exception:
        context.destroy(synchronize=False)
        raise
