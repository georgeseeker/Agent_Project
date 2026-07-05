"""Fixtures for tests."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from app.core.config import AppSettings
from app.core.ids import new_request_id, new_thread_id, new_user_id
from app.domain.models import AgentContext


@pytest.fixture
def test_settings():
    """Create test settings."""
    return AppSettings(
        app_env="test",
        log_level="DEBUG",
        chat_provider="openai",
        chat_model="gpt-4o-mini",
        chat_temperature=0.0,
        chat_timeout_seconds=60.0,
        chat_max_retries=2,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        vector_store_provider="chroma",
        vector_store_path=".data/test_vector_store",
        collection_name="test_documents",
        chunk_size=800,
        chunk_overlap=120,
        retrieval_top_k=5,
        weather_api_key=None,
        weather_timeout_seconds=10.0,
        enable_prompt_routing=True,
        enable_model_input_logging=False,
        enable_sensitive_data_logging=False,
        conversation_store="memory",
        max_agent_steps=12,
        agent_timeout_seconds=120.0,
        max_same_tool_calls=3,
    )


@pytest.fixture
def agent_context():
    """Create a test agent context."""
    return AgentContext(
        user_id="test_user",
        thread_id="test_thread",
        request_id="test_request",
        tenant_id="test_tenant",
        location="Beijing",
    )


@pytest.fixture
def mock_retriever():
    """Create a mock retriever."""
    from app.domain.models import RetrievedDocument

    mock = MagicMock()
    mock.retrieve.return_value = [
        RetrievedDocument(
            content="Test document content about AI.",
            source="/docs/test.txt",
            document_id="doc123",
            chunk_id="chunk456",
            score=0.95,
            page=1,
            title="Test Document",
        )
    ]
    return mock


@pytest.fixture
def mock_model():
    """Create a mock chat model."""
    mock = MagicMock()
    response = MagicMock()
    response.content = "Based on the document, AI stands for Artificial Intelligence."
    mock.invoke.return_value = response
    return mock


@pytest.fixture
def mock_conversation_store():
    """Create a mock conversation store."""
    from app.infrastructure.conversation import MemoryConversationStore
    return MemoryConversationStore()
