"""
Weather tool for getting weather information.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.domain.models import AgentContext
from app.domain.exceptions import ToolExecutionError, ValidationError, ExternalServiceError
from app.domain.ports import WeatherClientPort

logger = get_logger(__name__)


def build_weather_tool(weather_client: WeatherClientPort | None) -> Any:
    """
    Build a weather tool.

    Args:
        weather_client: Weather client (can be None if not configured)

    Returns:
        Configured tool function or disabled tool
    """

    def get_weather(
        location: str | None = None,
        context: AgentContext | None = None,
    ) -> dict:
        """
        Get weather information for a location.

        Use this tool when the user asks about:
        - Current weather conditions
        - Temperature or forecasts
        - Rain, snow, or other weather events

        Args:
            location: Specific location (city name or coordinates).
                     If not provided, uses user's default location.
            context: Agent context with user location (automatically injected)

        Returns:
            dict with weather information
        """
        # Determine location to use
        location_to_query = location

        if not location_to_query:
            if context and context.location:
                location_to_query = context.location
            else:
                return {
                    "success": False,
                    "error": "无法获取天气：未提供位置信息。请提供城市名称。",
                    "location_required": True,
                }

        logger.info(f"Weather tool called: location={location_to_query}")

        # If client not configured, return mock or error
        if not weather_client:
            return {
                "success": False,
                "error": "天气服务未配置。请配置天气 API key。",
                "location": location_to_query,
            }

        try:
            weather_data = weather_client.get_weather(location_to_query)

            return {
                "success": True,
                "location": weather_data["location"],
                "condition": weather_data["condition"],
                "temperature_c": weather_data["temperature_c"],
                "feels_like_c": weather_data["feels_like_c"],
                "source": weather_data["source"],
                "observed_at": weather_data["observed_at"],
            }

        except ValidationError as e:
            return {
                "success": False,
                "error": str(e),
                "location": location_to_query,
            }
        except ExternalServiceError as e:
            logger.error(f"Weather service error: {e}")
            return {
                "success": False,
                "error": f"天气服务暂时不可用：{e}",
                "location": location_to_query,
            }
        except Exception as e:
            logger.error(f"Weather tool failed: {e}")
            raise ToolExecutionError(f"获取天气失败: {e}") from e

    # Attach metadata
    get_weather.tool_name = "get_weather"
    get_weather.description = (
        "Get current weather information for a location. "
        "Use when user asks about weather, temperature, or forecasts. "
        "Requires a location name (city) or uses user's default location."
    )

    return get_weather


def resolve_user_location(context: AgentContext) -> str | None:
    """
    Resolve user's location from context.

    Args:
        context: Agent context

    Returns:
        Location string or None
    """
    return context.location if context else None


def get_current_date(context: AgentContext | None = None) -> str:
    """
    Get current date.

    Args:
        context: Agent context (optional)

    Returns:
        Current date string
    """
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    if context and hasattr(context, 'locale'):
        # Could use locale for formatting
        pass

    return now.strftime("%Y年%m月%d日")
