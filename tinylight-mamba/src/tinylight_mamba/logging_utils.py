import logging
import sys


def setup_logger(run_id="default", level="INFO"):
    logger = logging.getLogger(run_id)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        f"[{run_id}] [%(levelname)s] %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(run_id="default"):
    return logging.getLogger(run_id)
