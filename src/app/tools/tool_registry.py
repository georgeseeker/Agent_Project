"""
Tool registry for managing and building agent tools.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.services.rag_service import RagService
from app.domain.ports import WeatherClientPort
from app.tools.rag_tool import build_rag_tool
from app.tools.weather_tool import build_weather_tool
from app.tools.context_tool import build_context_tools
from app.tools.external_data_tool import build_external_data_tool

logger = get_logger(__name__)


class ToolRegistry:
    """
    Registry for building and managing agent tools.

    Provides a centralized way to:
    - Register tools based on configuration
    - Enable/disable tools per environment
    - Inject dependencies into tools
    """

    def __init__(
        self,
        rag_service: RagService | None = None,
        weather_client: WeatherClientPort | None = None,
        enable_external_data: bool = False,
    ):
        """
        Initialize the tool registry.

        Args:
            rag_service: RAG service for knowledge base search
            weather_client: Weather client for weather queries
            enable_external_data: Whether to enable external data tool
        """
        self._rag_service = rag_service
        self._weather_client = weather_client
        self._enable_external_data = enable_external_data

    def build(self) -> list[Any]:
        """
        Build the list of available tools.

        Returns:
            List of configured tool functions
        """
        tools: list[Any] = []

        # RAG tool
        if self._rag_service:
            tools.append(build_rag_tool(self._rag_service))
            logger.info("Registered: search_knowledge_base")
        else:
            logger.warning("RAG service not configured, search tool disabled")

        # Weather tool
        if self._weather_client:
            tools.append(build_weather_tool(self._weather_client))
            logger.info("Registered: get_weather")
        else:
            # Still register but with None client (returns error message)
            tools.append(build_weather_tool(None))
            logger.info("Registered: get_weather (no API key)")

        # Context tools
        context_tools = build_context_tools()
        tools.extend(context_tools)
        logger.info(f"Registered: {[t.tool_name for t in context_tools]}")

        # External data tool
        if self._enable_external_data:
            tools.append(build_external_data_tool())
            logger.info("Registered: fetch_external_data")
        else:
            logger.info("External data tool disabled")

        return tools

    def get_tools_by_name(self, tools: list[Any], names: list[str]) -> list[Any]:
        """
        Filter tools by name.

        Args:
            tools: All available tools
            names: Tool names to include

        Returns:
            Filtered list of tools
        """
        return [t for t in tools if getattr(t, "tool_name", None) in names]
