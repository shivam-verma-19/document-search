import json
import logging
import sys
from datetime import datetime, timezone


def _configure_json_logger(logger: logging.Logger) -> None:
    if any(
        getattr(handler, "_structured_json_handler", False)
        for handler in logger.handlers
    ):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler._structured_json_handler = True
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(
    logger: logging.Logger,
    level: int,
    *,
    service: str,
    action: str,
    **fields,
) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "service": service,
        "action": action,
        "level": logging.getLevelName(level),
        **fields,
    }
    _configure_json_logger(logger)
    logger.log(level, json.dumps(event, separators=(",", ":")))
