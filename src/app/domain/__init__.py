"""Domain module."""
from app.domain.models import (
    AgentContext,
    RetrievedDocument,
    Citation,
    RagResponse,
    IndexResult,
    WeatherData,
)
from app.domain.exceptions import (
    AppError,
    ConfigurationError,
    ModelProviderError,
    RetrievalError,
    IndexingError,
    ToolExecutionError,
    ExternalServiceError,
    AgentExecutionError,
    ConversationStoreError,
    ValidationError,
)
from app.domain.ports import (
    RetrieverPort,
    ChatModelPort,
    WeatherClientPort,
    ConversationStorePort,
    DocumentLoaderPort,
    TextSplitterPort,
)

__all__ = [
    "AgentContext",
    "RetrievedDocument",
    "Citation",
    "RagResponse",
    "IndexResult",
    "WeatherData",
    "AppError",
    "ConfigurationError",
    "ModelProviderError",
    "RetrievalError",
    "IndexingError",
    "ToolExecutionError",
    "ExternalServiceError",
    "AgentExecutionError",
    "ConversationStoreError",
    "ValidationError",
    "RetrieverPort",
    "ChatModelPort",
    "WeatherClientPort",
    "ConversationStorePort",
    "DocumentLoaderPort",
    "TextSplitterPort",
]
