"""
Domain ports (interfaces) for the Agent application.
"""
from typing import Protocol, Sequence

from app.domain.models import RetrievedDocument


class RetrieverPort(Protocol):
    """Protocol for vector store retrieval."""

    def retrieve(
        self,
        query: str,
        *,
        user_id: str,
        tenant_id: str | None,
        top_k: int,
    ) -> Sequence[RetrievedDocument]:
        """Retrieve relevant documents for a query."""
        ...


class ChatModelPort(Protocol):
    """Protocol for chat model invocation."""

    def invoke(self, messages, **kwargs):
        """Invoke the chat model."""
        ...

    def stream(self, messages, **kwargs):
        """Stream the chat model response."""
        ...


class WeatherClientPort(Protocol):
    """Protocol for weather service client."""

    def get_weather(self, location: str) -> dict:
        """Get weather information for a location."""
        ...


class ConversationStorePort(Protocol):
    """Protocol for conversation storage."""

    def load(self, user_id: str, thread_id: str) -> list[dict]:
        """Load conversation history for a user and thread."""
        ...

    def append(
        self,
        user_id: str,
        thread_id: str,
        message: dict,
    ) -> None:
        """Append a message to conversation history."""
        ...

    def clear(self, user_id: str, thread_id: str) -> None:
        """Clear conversation history."""
        ...


class DocumentLoaderPort(Protocol):
    """Protocol for document loading."""

    def load(self, path: str) -> list[dict]:
        """Load documents from a path."""
        ...


class TextSplitterPort(Protocol):
    """Protocol for text splitting."""

    def split_text(self, text: str, metadata: dict) -> list[dict]:
        """Split text into chunks with metadata."""
        ...
