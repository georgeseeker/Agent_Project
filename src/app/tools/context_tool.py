"""
Context tools for accessing user context information.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.domain.models import AgentContext

logger = get_logger(__name__)


def build_context_tools() -> list[Any]:
    """
    Build context access tools.

    These tools provide minimal context information to the agent
    without exposing full user identity.

    Returns:
        List of tool functions
    """

    def get_current_date() -> str:
        """
        Get the current date.

        Returns:
            Current date string
        """
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def get_user_timezone(context: AgentContext | None = None) -> str:
        """
        Get the user's timezone.

        Args:
            context: Agent context (optional)

        Returns:
            Timezone name (e.g., 'Asia/Shanghai')
        """
        if context and context.timezone_name:
            return context.timezone_name
        return "Asia/Shanghai"

    def get_user_locale(context: AgentContext | None = None) -> str:
        """
        Get the user's preferred locale.

        Args:
            context: Agent context (optional)

        Returns:
            Locale string (e.g., 'zh-CN')
        """
        if context and context.locale:
            return context.locale
        return "zh-CN"

    # Attach metadata
    get_current_date.tool_name = "get_current_date"
    get_current_date.description = "Get the current date."

    get_user_timezone.tool_name = "get_user_timezone"
    get_user_timezone.description = "Get the user's timezone."

    get_user_locale.tool_name = "get_user_locale"
    get_user_locale.description = "Get the user's preferred language/locale."

    return [get_current_date, get_user_timezone, get_user_locale]


# Note: get_user_id is deliberately NOT exposed as a tool
# User ID should only be used for filtering, not exposed to the model
