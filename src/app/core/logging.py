"""
Structured logging utilities for the Agent application.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from app.core.ids import hash_user_id


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        log_data: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add extra fields from record
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id
        if hasattr(record, "thread_id"):
            log_data["thread_id"] = record.thread_id
        if hasattr(record, "user_id_hash"):
            log_data["user_id_hash"] = record.user_id_hash
        if hasattr(record, "tool_name"):
            log_data["tool_name"] = record.tool_name
        if hasattr(record, "duration_ms"):
            log_data["duration_ms"] = record.duration_ms
        if hasattr(record, "status"):
            log_data["status"] = record.status
        if hasattr(record, "model_name"):
            log_data["model_name"] = record.model_name
        if hasattr(record, "event"):
            log_data["event"] = record.event

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data, ensure_ascii=False)


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configure application logging.

    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        Configured root logger
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a module."""
    return logging.getLogger(name)


class LogContext:
    """Context manager for adding structured fields to logs."""

    def __init__(self, logger: logging.Logger, **kwargs: Any):
        self.logger = logger
        self.extra = kwargs
        self._old_factory = None

    def __enter__(self) -> LogContext:
        old_factory = logging.getLogRecordFactory()

        def record_factory(*args: Any, **kwargs_inner: Any) -> logging.LogRecord:
            record = old_factory(*args, **kwargs_inner)
            for key, value in self.extra.items():
                setattr(record, key, value)
            return record

        logging.setLogRecordFactory(record_factory)
        self._old_factory = old_factory
        return self

    def __exit__(self, *args: Any) -> None:
        if self._old_factory:
            logging.setLogRecordFactory(self._old_factory)


def log_agent_event(
    logger: logging.Logger,
    event: str,
    request_id: str,
    *,
    thread_id: str | None = None,
    user_id: str | None = None,
    tool_name: str | None = None,
    duration_ms: float | None = None,
    status: str | None = None,
    model_name: str | None = None,
    **extra: Any,
) -> None:
    """
    Log an agent event with structured fields.

    Args:
        logger: Logger instance
        event: Event name
        request_id: Request identifier
        thread_id: Thread identifier
        user_id: User identifier (will be hashed)
        tool_name: Tool name if applicable
        duration_ms: Duration in milliseconds
        status: Status (success, error)
        model_name: Model name if applicable
        **extra: Additional fields
    """
    user_id_hash = hash_user_id(user_id) if user_id else None

    extra_values = {
        "event": event,
        "request_id": request_id,
        "thread_id": thread_id,
        "user_id_hash": user_id_hash,
        "tool_name": tool_name,
        "duration_ms": duration_ms,
        "status": status,
        "model_name": model_name,
    }
    extra_values.update(extra)

    with LogContext(logger, **extra_values):
        logger.info(f"Agent event: {event}")
