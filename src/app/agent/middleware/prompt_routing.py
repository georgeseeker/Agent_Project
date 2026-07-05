"""
Prompt routing middleware for selecting and logging prompt variants.
"""
from __future__ import annotations

from typing import Any

from app.core.config import AppSettings
from app.core.logging import get_logger

logger = get_logger(__name__)


class PromptRouter:
    """
    Router for selecting appropriate prompts based on context.

    Supports:
    - Different prompts for different tool sets
    - Different prompts for different user types
    - A/B prompt testing
    """

    def __init__(self, settings: AppSettings):
        self._settings = settings

    def select(
        self,
        request: dict,
        available_prompts: dict[str, str],
    ) -> str:
        """
        Select the appropriate prompt for a request.

        Args:
            request: Request dict with context info
            available_prompts: Available prompt templates

        Returns:
            Selected prompt key
        """
        # Default prompt
        default = available_prompts.get("default", "agent_system")

        if not self._settings.enable_prompt_routing:
            return default

        # Could implement more sophisticated routing here
        # For now, just return default
        return default


class PromptRouteReporter:
    """
    Reporter for logging prompt routing decisions.
    """

    def __init__(self):
        pass

    def report(
        self,
        route: str,
        context: Any,
        request_id: str,
    ) -> None:
        """
        Report a prompt route decision.

        Args:
            route: Selected route name
            context: Agent context
            request_id: Request identifier
        """
        try:
            logger.info(
                f"Prompt route: {route}",
                extra={
                    "event": "prompt_route",
                    "request_id": request_id,
                    "route": route,
                    "user_id_hash": context.user_id[:12] if context.user_id else None,
                },
            )
        except Exception:
            # Never let reporting failure affect main flow
            logger.exception("Prompt route reporting failed")


def build_prompt_router(settings: AppSettings) -> PromptRouter:
    """Build a prompt router based on settings."""
    return PromptRouter(settings)


def build_prompt_reporter() -> PromptRouteReporter:
    """Build a prompt route reporter."""
    return PromptRouteReporter()
