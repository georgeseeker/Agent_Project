"""
Monitoring middleware for tool execution tracking.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from app.core.logging import get_logger, log_agent_event
from app.core.ids import hash_user_id

logger = get_logger(__name__)


class ToolMonitoringMiddleware:
    """
    Middleware for monitoring tool execution.

    Logs:
    - Tool start/end
    - Duration
    - Success/failure status
    - User ID hash (not raw user ID)
    """

    def __init__(self):
        pass

    def wrap_tool(
        self,
        tool_func: Callable,
        tool_name: str,
        user_id: str | None = None,
        request_id: str | None = None,
    ) -> Callable:
        """
        Wrap a tool function with monitoring.

        Args:
            tool_func: The tool function to wrap
            tool_name: Name of the tool
            user_id: User identifier (will be hashed for logging)
            request_id: Request identifier for tracing

        Returns:
            Wrapped function
        """
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            status = "success"

            log_agent_event(
                logger,
                event="tool_start",
                request_id=request_id or "unknown",
                user_id=user_id,
                tool_name=tool_name,
            )

            try:
                result = tool_func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                raise
            finally:
                duration_ms = (time.time() - start_time) * 1000

                log_agent_event(
                    logger,
                    event="tool_end",
                    request_id=request_id or "unknown",
                    user_id=user_id,
                    tool_name=tool_name,
                    duration_ms=round(duration_ms, 2),
                    status=status,
                )

        return wrapped


class MonitoringContext:
    """Context manager for monitoring a block of code."""

    def __init__(
        self,
        event_name: str,
        request_id: str,
        *,
        user_id: str | None = None,
        tool_name: str | None = None,
        **extra: Any,
    ):
        self.event_name = event_name
        self.request_id = request_id
        self.user_id = user_id
        self.tool_name = tool_name
        self.extra = extra
        self.start_time: float = 0
        self.status = "success"

    def __enter__(self) -> "MonitoringContext":
        self.start_time = time.time()
        log_agent_event(
            logger,
            event=f"{self.event_name}_start",
            request_id=self.request_id,
            user_id=self.user_id,
            tool_name=self.tool_name,
            **self.extra,
        )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        duration_ms = (time.time() - self.start_time) * 1000
        self.status = "error" if exc_type else "success"

        try:
            log_agent_event(
                logger,
                event=f"{self.event_name}_end",
                request_id=self.request_id,
                user_id=self.user_id,
                tool_name=self.tool_name,
                duration_ms=round(duration_ms, 2),
                status=self.status,
                **self.extra,
            )
        except Exception:
            # Never let monitoring failure affect main flow
            logger.exception("Monitoring log failed")
