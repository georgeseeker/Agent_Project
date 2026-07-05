"""
Model logging middleware for tracking model calls.
"""
from __future__ import annotations

import time
from typing import Any

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.core.security import mask_sensitive_data
from app.core.ids import hash_user_id

logger = get_logger(__name__)


class ModelLoggingMiddleware:
    """
    Middleware for logging model input/output.

    By default, logs only metadata:
    - Model name
    - Message count
    - Input character count
    - Estimated tokens
    - Request ID
    - Whether tool calls present
    - Latency

    Does NOT log:
    - Full system prompt
    - Full user messages
    - Retrieved documents
    - API keys
    """

    def __init__(self, settings: AppSettings):
        self._settings = settings
        self._enable_sensitive = settings.enable_sensitive_data_logging

    def log_model_input(
        self,
        model_name: str,
        messages: list,
        request_id: str,
        user_id: str | None = None,
    ) -> None:
        """
        Log model input metadata.

        Args:
            model_name: Name of the model
            messages: Chat messages
            request_id: Request identifier
            user_id: User identifier (hashed)
        """
        user_hash = hash_user_id(user_id) if user_id else None

        # Count messages
        msg_count = len(messages)

        # Estimate input chars
        input_chars = sum(
            len(m.get("content", "")) if isinstance(m, dict) else len(str(m))
            for m in messages
        )

        # Check for tool calls
        has_tools = any(
            "tool_calls" in (m.get("additional_kwargs", {}) if isinstance(m, dict) else str(m))
            for m in messages
        )

        # Estimate tokens (rough approximation: 4 chars per token)
        estimated_tokens = input_chars // 4

        log_data = {
            "event": "model_input",
            "request_id": request_id,
            "user_id_hash": user_hash,
            "model_name": model_name,
            "message_count": msg_count,
            "input_chars": input_chars,
            "estimated_tokens": estimated_tokens,
            "has_tool_calls": has_tools,
        }

        if self._enable_sensitive and self._settings.app_env == "local":
            # Only log full content in local dev with explicit flag
            full_content = " | ".join(
                str(m.get("content", ""))[:200] if isinstance(m, dict) else str(m)[:200]
                for m in messages
            )
            log_data["content_preview"] = mask_sensitive_data(full_content[:500])
            log_data["_risk"] = "contains user content"

        logger.info(
            f"Model input: model={model_name}, msgs={msg_count}, "
            f"chars={input_chars}, tokens~{estimated_tokens}, "
            f"tools={has_tools}",
            extra=log_data,
        )

    def log_model_output(
        self,
        model_name: str,
        output: Any,
        duration_ms: float,
        request_id: str,
        user_id: str | None = None,
    ) -> None:
        """
        Log model output metadata.

        Args:
            model_name: Name of the model
            output: Model output
            duration_ms: Request duration in milliseconds
            request_id: Request identifier
            user_id: User identifier (hashed)
        """
        user_hash = hash_user_id(user_id) if user_id else None

        # Count output tokens (rough estimate)
        output_text = str(output)
        output_chars = len(output_text)
        estimated_tokens = output_chars // 4

        log_data = {
            "event": "model_output",
            "request_id": request_id,
            "user_id_hash": user_hash,
            "model_name": model_name,
            "output_chars": output_chars,
            "estimated_tokens": estimated_tokens,
            "duration_ms": round(duration_ms, 2),
        }

        if self._enable_sensitive and self._settings.app_env == "local":
            log_data["output_preview"] = output_text[:500]
            log_data["_risk"] = "contains model output"

        logger.info(
            f"Model output: model={model_name}, chars={output_chars}, "
            f"tokens~{estimated_tokens}, duration={duration_ms:.0f}ms",
            extra=log_data,
        )
