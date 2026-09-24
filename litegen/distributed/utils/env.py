import os
from dataclasses import dataclass


def parse_env(env_name):
    """
    parse environment variable.

    Args:
        env_name(str): environment variable name.
    """
    value = os.getenv(env_name)
    if value in ["True", "ON", "1"]:
        return True
    elif value in [None, "False", "OFF", "0"]:
        return False
    else:
        raise NotImplementedError()


@dataclass
class EnvSetting:
    """Environment variable"""

    COMM_TIMEOUT = int(os.environ.get("COMM_TIMEOUT", 1800))

    # torch distributed launcher environment
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", RANK % LOCAL_WORLD_SIZE))

    if RANK is None or WORLD_SIZE is None:
        raise NotImplementedError("Can't parse RANK and WORLD_SIZE from the torch distributed launcher environment.")
