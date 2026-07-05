"""
Agent events for structured communication between agent and UI.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AgentEvent(BaseModel):
    """
    Unified event structure for agent-UI communication.

    The UI should only consume AgentEvent, not raw framework events.
    """
    type: Literal[
        "status",
        "token",
        "tool_start",
        "tool_end",
        "citation",
        "error",
        "final",
    ]
    message: str | None = None
    data: dict = Field(default_factory=dict)

    def model_dump(self, **kwargs) -> dict:
        """Serialize event to dict."""
        return {
            "type": self.type,
            "message": self.message,
            "data": self.data,
        }


def status_event(message: str, data: dict | None = None) -> AgentEvent:
    """Create a status event."""
    return AgentEvent(type="status", message=message, data=data or {})


def token_event(content: str, data: dict | None = None) -> AgentEvent:
    """Create a token event (streamed text)."""
    return AgentEvent(type="token", message=content, data=data or {})


def tool_start_event(tool_name: str, tool_input: dict | None = None) -> AgentEvent:
    """Create a tool start event."""
    return AgentEvent(
        type="tool_start",
        message=f"使用工具: {tool_name}",
        data={
            "tool_name": tool_name,
            "tool_input": tool_input or {},
        },
    )


def tool_end_event(tool_name: str, tool_result: dict | None = None) -> AgentEvent:
    """Create a tool end event."""
    return AgentEvent(
        type="tool_end",
        message=f"工具完成: {tool_name}",
        data={
            "tool_name": tool_name,
            "tool_result": tool_result or {},
        },
    )


def citation_event(source: str, page: int | None = None, title: str | None = None) -> AgentEvent:
    """Create a citation event."""
    return AgentEvent(
        type="citation",
        message=f"引用: {source}" + (f"，第 {page} 页" if page else ""),
        data={
            "source": source,
            "page": page,
            "title": title,
        },
    )


def error_event(message: str, error_code: str | None = None) -> AgentEvent:
    """Create an error event."""
    return AgentEvent(
        type="error",
        message=message,
        data={"error_code": error_code},
    )


def final_event(message: str, data: dict | None = None) -> AgentEvent:
    """Create a final event (agent finished)."""
    return AgentEvent(
        type="final",
        message=message,
        data=data or {},
    )
