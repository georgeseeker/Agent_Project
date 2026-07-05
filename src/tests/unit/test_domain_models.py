"""Tests for domain models."""
import pytest
from datetime import datetime, timezone

from app.core.ids import new_request_id, new_thread_id, new_user_id, content_hash
from app.domain.models import (
    AgentContext,
    RetrievedDocument,
    Citation,
    RagResponse,
    IndexResult,
    WeatherData,
)


class TestAgentContext:
    """Tests for AgentContext."""

    def test_create_context(self):
        """Test creating an agent context."""
        ctx = AgentContext(
            user_id="user123",
            thread_id="thread456",
            request_id="req789",
        )

        assert ctx.user_id == "user123"
        assert ctx.thread_id == "thread456"
        assert ctx.request_id == "req789"
        assert ctx.tenant_id is None
        assert ctx.locale == "zh-CN"  # default
        assert ctx.timezone_name == "Asia/Shanghai"  # default

    def test_context_with_custom_values(self):
        """Test context with custom values."""
        ctx = AgentContext(
            user_id="user123",
            thread_id="thread456",
            request_id="req789",
            tenant_id="tenant001",
            location="Shanghai",
            locale="en-US",
            timezone_name="America/New_York",
        )

        assert ctx.tenant_id == "tenant001"
        assert ctx.location == "Shanghai"
        assert ctx.locale == "en-US"
        assert ctx.timezone_name == "America/New_York"

    def test_context_immutable(self):
        """Test that context is immutable."""
        ctx = AgentContext(
            user_id="user123",
            thread_id="thread456",
            request_id="req789",
        )

        with pytest.raises(Exception):  # frozen dataclass
            ctx.user_id = "other"


class TestRetrievedDocument:
    """Tests for RetrievedDocument."""

    def test_create_document(self):
        """Test creating a retrieved document."""
        doc = RetrievedDocument(
            content="Test content",
            source="/path/to/file.txt",
            document_id="doc123",
            chunk_id="chunk456",
        )

        assert doc.content == "Test content"
        assert doc.score is None  # optional
        assert doc.metadata == {}

    def test_document_with_metadata(self):
        """Test document with full metadata."""
        doc = RetrievedDocument(
            content="Test content",
            source="/path/to/file.txt",
            document_id="doc123",
            chunk_id="chunk456",
            score=0.95,
            page=5,
            title="My Document",
            metadata={"custom": "value"},
        )

        assert doc.score == 0.95
        assert doc.page == 5
        assert doc.title == "My Document"
        assert doc.metadata["custom"] == "value"


class TestCitation:
    """Tests for Citation."""

    def test_create_citation(self):
        """Test creating a citation."""
        citation = Citation(
            source="/path/to/file.txt",
            document_id="doc123",
            chunk_id="chunk456",
        )

        assert citation.page is None  # optional
        assert citation.title is None  # optional


class TestRagResponse:
    """Tests for RagResponse."""

    def test_response_with_evidence(self):
        """Test RAG response with evidence."""
        citation = Citation(
            source="/docs/guide.pdf",
            document_id="doc123",
            chunk_id="chunk456",
            page=3,
            title="User Guide",
        )

        response = RagResponse(
            answer="The answer is 42.",
            citations=[citation],
            no_evidence=False,
        )

        assert response.no_evidence is False
        assert len(response.citations) == 1
        assert response.citations[0].page == 3

    def test_response_no_evidence(self):
        """Test RAG response without evidence."""
        response = RagResponse(
            answer="当前知识库中没有足够证据回答该问题。",
            citations=[],
            no_evidence=True,
        )

        assert response.no_evidence is True
        assert len(response.citations) == 0


class TestIDGeneration:
    """Tests for ID generation utilities."""

    def test_request_id_format(self):
        """Test request ID format."""
        req_id = new_request_id()
        assert req_id.startswith("req_")
        assert len(req_id) == 20  # req_ + 16 hex chars

    def test_thread_id_format(self):
        """Test thread ID format."""
        thread_id = new_thread_id()
        assert thread_id.startswith("th_")
        assert len(thread_id) == 19  # th_ + 16 hex chars

    def test_user_id_format(self):
        """Test user ID format."""
        user_id = new_user_id()
        assert user_id.startswith("usr_")
        assert len(user_id) == 20

    def test_content_hash(self):
        """Test content hashing."""
        hash1 = content_hash("Hello World")
        hash2 = content_hash("Hello World")
        hash3 = content_hash("Different text")

        assert hash1 == hash2  # same content
        assert hash1 != hash3  # different content
        assert len(hash1) == 64  # SHA256 hex length

    def test_unique_ids(self):
        """Test that IDs are unique."""
        ids = [new_request_id() for _ in range(100)]
        assert len(set(ids)) == 100  # all unique
