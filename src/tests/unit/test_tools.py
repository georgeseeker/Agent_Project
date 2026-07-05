"""Tests for tools."""
import pytest
from unittest.mock import MagicMock

from app.domain.models import AgentContext
from app.services.rag_service import RagService
from app.tools.rag_tool import build_rag_tool
from app.tools.weather_tool import build_weather_tool, get_current_date


class TestRagTool:
    """Tests for RAG tool."""

    def test_rag_tool_returns_structured_payload(self):
        """Test that RAG tool returns structured JSON."""
        mock_rag_service = MagicMock()
        mock_rag_service.answer.return_value = MagicMock(
            answer="Test answer",
            no_evidence=False,
            citations=[],
        )

        tool = build_rag_tool(mock_rag_service)

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        result = tool("test query", context=ctx)

        assert "answer" in result
        assert "has_evidence" in result
        assert "no_evidence" in result
        assert "citations" in result
        assert result["has_evidence"] is True

    def test_rag_tool_with_no_evidence(self):
        """Test RAG tool when no evidence found."""
        mock_rag_service = MagicMock()
        mock_rag_service.answer.return_value = MagicMock(
            answer="No evidence",
            no_evidence=True,
            citations=[],
        )

        tool = build_rag_tool(mock_rag_service)

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        result = tool("test query", context=ctx)

        assert result["no_evidence"] is True
        assert result["has_evidence"] is False


class TestWeatherTool:
    """Tests for weather tool."""

    def test_weather_without_location_returns_error(self):
        """Test weather tool without location returns user-friendly error."""
        tool = build_weather_tool(None)

        result = tool(location=None, context=None)

        assert result["success"] is False
        assert "location_required" in result or "error" in result

    def test_weather_with_context_location(self):
        """Test weather tool uses context location."""
        mock_client = MagicMock()
        mock_client.get_weather.return_value = {
            "location": "Beijing",
            "condition": "Sunny",
            "temperature_c": 25.0,
            "feels_like_c": 26.0,
            "source": "mock",
            "observed_at": "2024-01-01T00:00:00Z",
        }

        tool = build_weather_tool(mock_client)

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
            location="Beijing",
        )

        result = tool(location=None, context=ctx)

        assert result["success"] is True
        assert result["location"] == "Beijing"
        mock_client.get_weather.assert_called_once_with("Beijing")

    def test_weather_with_explicit_location(self):
        """Test weather tool uses explicit location over context."""
        mock_client = MagicMock()
        mock_client.get_weather.return_value = {
            "location": "Shanghai",
            "condition": "Cloudy",
            "temperature_c": 20.0,
            "feels_like_c": 19.0,
            "source": "mock",
            "observed_at": "2024-01-01T00:00:00Z",
        }

        tool = build_weather_tool(mock_client)

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
            location="Beijing",  # Context location
        )

        result = tool(location="Shanghai", context=ctx)  # Explicit location

        assert result["success"] is True
        assert result["location"] == "Shanghai"
        mock_client.get_weather.assert_called_once_with("Shanghai")


class TestContextTools:
    """Tests for context tools."""

    def test_get_current_date(self):
        """Test get_current_date returns valid date."""
        date = get_current_date()
        assert date  # Should be a non-empty string
        assert len(date) > 0
