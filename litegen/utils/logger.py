"""Logging helpers shared by LiteGen training entrypoints."""

import logging
import os

import torch.distributed as dist


def create_logger(logging_dir):
    """Create a console logger and, on rank zero, an optional file logger."""

    logger = logging.getLogger("LiteGen")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    is_rank_zero = not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0
    if not is_rank_zero:
        logger.addHandler(logging.NullHandler())
        return logger

    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if logging_dir is not None:
        os.makedirs(logging_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(logging_dir, "train.log"))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
