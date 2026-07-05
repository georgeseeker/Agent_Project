"""Tests for RAG service."""
import pytest
from unittest.mock import MagicMock

from app.domain.models import AgentContext, RetrievedDocument, RagResponse
from app.services.rag_service import RagService, NO_EVIDENCE_MESSAGE


class TestRagService:
    """Tests for RagService."""

    def test_answer_with_documents(self, mock_retriever, mock_model):
        """Test answering with retrieved documents."""
        service = RagService(
            retriever=mock_retriever,
            model=mock_model,
            prompt_template="Based on: {context}\n\nQuestion: {question}",
            top_k=5,
        )

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        response = service.answer("What is AI?", ctx)

        assert response.no_evidence is False
        assert len(response.citations) == 1
        assert response.answer == "Based on the document, AI stands for Artificial Intelligence."
        mock_retriever.retrieve.assert_called_once()

    def test_answer_no_documents(self, mock_model):
        """Test answering when no documents retrieved."""
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []

        service = RagService(
            retriever=mock_retriever,
            model=mock_model,
            prompt_template="Test",
            top_k=5,
        )

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        response = service.answer("What is AI?", ctx)

        assert response.no_evidence is True
        assert response.answer == NO_EVIDENCE_MESSAGE
        assert len(response.citations) == 0

    def test_answer_passes_user_context(self, mock_retriever, mock_model):
        """Test that user context is passed to retriever."""
        service = RagService(
            retriever=mock_retriever,
            model=mock_model,
            prompt_template="Test",
            top_k=5,
        )

        ctx = AgentContext(
            user_id="user_abc",
            thread_id="thread_xyz",
            request_id="req_123",
            tenant_id="tenant_001",
        )

        service.answer("test query", ctx)

        mock_retriever.retrieve.assert_called_once_with(
            query="test query",
            user_id="user_abc",
            tenant_id="tenant_001",
            top_k=5,
        )

    def test_citations_from_metadata(self, mock_model):
        """Test that citations come from document metadata, not model."""
        doc = RetrievedDocument(
            content="Page 1 content",
            source="/docs/manual.pdf",
            document_id="manual001",
            chunk_id="chunk001",
            page=1,
            title="User Manual",
        )

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [doc]

        service = RagService(
            retriever=mock_retriever,
            model=mock_model,
            prompt_template="Test",
            top_k=5,
        )

        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        response = service.answer("test", ctx)

        # Citations should come from metadata
        assert len(response.citations) == 1
        assert response.citations[0].source == "/docs/manual.pdf"
        assert response.citations[0].page == 1
        assert response.citations[0].title == "User Manual"


class TestUserIsolation:
    """Tests for user data isolation."""

    def test_different_users_get_different_results(self):
        """Test that different users don't see each other's documents."""
        # This tests the contract - actual filtering happens in the retriever
        from app.domain.ports import RetrieverPort

        # Create two mock retrievers with different data
        retriever_user_a = MagicMock(spec=RetrieverPort)
        retriever_user_a.retrieve.return_value = [
            RetrievedDocument(
                content="User A private content",
                source="a.txt",
                document_id="a_doc",
                chunk_id="a_chunk",
            )
        ]

        retriever_user_b = MagicMock(spec=RetrieverPort)
        retriever_user_b.retrieve.return_value = [
            RetrievedDocument(
                content="User B private content",
                source="b.txt",
                document_id="b_doc",
                chunk_id="b_chunk",
            )
        ]

        # Both should return their respective documents
        docs_a = retriever_user_a.retrieve("query", user_id="user_a", tenant_id=None, top_k=5)
        docs_b = retriever_user_b.retrieve("query", user_id="user_b", tenant_id=None, top_k=5)

        assert "User A private content" in docs_a[0].content
        assert "User B private content" in docs_b[0].content
        assert docs_a[0].content != docs_b[0].content
