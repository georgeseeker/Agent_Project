"""
Domain exceptions for the Agent application.
"""


class AppError(Exception):
    """Base application error."""
    pass


class ConfigurationError(AppError):
    """Configuration is missing or invalid."""
    pass


class ModelProviderError(AppError):
    """Model provider initialization or invocation failed."""
    pass


class RetrievalError(AppError):
    """Vector store retrieval failed."""
    pass


class IndexingError(AppError):
    """Document indexing failed."""
    pass


class ToolExecutionError(AppError):
    """Tool execution failed."""
    pass


class ExternalServiceError(AppError):
    """External service call failed."""
    pass


class AgentExecutionError(AppError):
    """Agent execution failed."""
    pass


class ConversationStoreError(AppError):
    """Conversation store operation failed."""
    pass


class ValidationError(AppError):
    """Input validation failed."""
    pass
