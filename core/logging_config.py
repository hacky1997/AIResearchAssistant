"""
core/logging_config.py

Structured logging — JSON in production (Railway), coloured text locally.

Usage:
    from core.logging_config import setup_logging
    setup_logging()   # call once in api/main.py lifespan

Environment variables:
    LOG_FORMAT = "json" | "text"   (default: "text")
    LOG_LEVEL  = "DEBUG" | "INFO" | "WARNING" | "ERROR"  (default: "INFO")
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log: dict = {
            "time":    datetime.now(timezone.utc).isoformat(),
            "level":   record.levelname,
            "module":  record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log["exception"] = self.formatException(record.exc_info)
        # Include any extra fields
        skip = {
            "name", "msg", "args", "levelname", "levelno", "pathname",
            "filename", "module", "exc_info", "exc_text", "stack_info",
            "lineno", "funcName", "created", "msecs", "relativeCreated",
            "thread", "threadName", "processName", "process", "message",
            "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                log[k] = v
        return json.dumps(log, default=str)


class _TextFormatter(logging.Formatter):
    _COLOURS = {
        "DEBUG":    "\x1b[38;5;240m",
        "INFO":     "\x1b[32m",
        "WARNING":  "\x1b[33m",
        "ERROR":    "\x1b[31m",
        "CRITICAL": "\x1b[41m",
    }
    _GREY  = "\x1b[38;5;240m"
    _RESET = "\x1b[0m"

    def format(self, record: logging.LogRecord) -> str:
        colour = self._COLOURS.get(record.levelname, self._RESET)
        ts     = datetime.now(timezone.utc).strftime("%H:%M:%S")
        return (
            f"{self._GREY}{ts}{self._RESET} "
            f"{colour}{record.levelname:<8}{self._RESET} "
            f"{record.name}: {record.getMessage()}"
        )


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger. Call once at app startup."""
    fmt       = os.environ.get("LOG_FORMAT", "text").lower()
    log_level = os.environ.get("LOG_LEVEL", level).upper()

    formatter = _JSONFormatter() if fmt == "json" else _TextFormatter()
    handler   = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level, logging.INFO))
    root.handlers.clear()
    root.addHandler(handler)

    # Silence noisy libraries
    for lib in ("httpx", "httpcore", "urllib3", "sentence_transformers", "openai"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        f"Logging ready | format={fmt} | level={log_level}"
    )
