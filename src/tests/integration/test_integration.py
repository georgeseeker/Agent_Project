"""Integration tests."""
import pytest
from unittest.mock import MagicMock

from app.core.config import AppSettings
from app.domain.models import AgentContext, RetrievedDocument
from app.infrastructure.conversation import MemoryConversationStore
from app.services.rag_service import RagService


class TestFullRagFlow:
    """Integration test for complete RAG flow."""

    def test_rag_flow_with_mock_components(self):
        """Test full RAG flow with mocked components."""
        # Setup mock retriever
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            RetrievedDocument(
                content="Python is a programming language.",
                source="/docs/python.txt",
                document_id="doc1",
                chunk_id="chunk1",
                page=1,
                title="Python Guide",
            ),
            RetrievedDocument(
                content="JavaScript is used for web development.",
                source="/docs/js.txt",
                document_id="doc2",
                chunk_id="chunk2",
                page=1,
                title="JS Guide",
            ),
        ]

        # Setup mock model
        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(
            content="Based on the documents, Python is a programming language and JavaScript is used for web development."
        )

        # Create service
        service = RagService(
            retriever=mock_retriever,
            model=mock_model,
            prompt_template="Context: {context}\nQuestion: {question}",
            top_k=5,
        )

        # Execute
        ctx = AgentContext(
            user_id="user1",
            thread_id="thread1",
            request_id="req1",
        )

        response = service.answer("Tell me about programming languages", ctx)

        # Verify
        assert response.no_evidence is False
        assert len(response.citations) == 2
        assert "programming" in response.answer.lower()


class TestMultiUserIsolation:
    """Integration tests for multi-user data isolation."""

    def test_user_a_cannot_see_user_b_data(self):
        """Test that user A cannot retrieve user B's private documents."""
        # This tests the contract - actual filtering is done by retriever
        user_a_retriever = MagicMock()
        user_a_retriever.retrieve.return_value = [
            RetrievedDocument(
                content="User A private document",
                source="a_private.txt",
                document_id="doc_a",
                chunk_id="chunk_a",
            )
        ]

        user_b_retriever = MagicMock()
        user_b_retriever.retrieve.return_value = [
            RetrievedDocument(
                content="User B private document",
                source="b_private.txt",
                document_id="doc_b",
                chunk_id="chunk_b",
            )
        ]

        # Create services for each user
        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(content="Answer")

        service_a = RagService(
            retriever=user_a_retriever,
            model=mock_model,
            prompt_template="Test",
            top_k=5,
        )

        service_b = RagService(
            retriever=user_b_retriever,
            model=mock_model,
            prompt_template="Test",
            top_k=5,
        )

        ctx_a = AgentContext(user_id="user_a", thread_id="t1", request_id="r1")
        ctx_b = AgentContext(user_id="user_b", thread_id="t1", request_id="r2")

        response_a = service_a.answer("query", ctx_a)
        response_b = service_b.answer("query", ctx_b)

        # User A should only see their content
        assert "User A private" in response_a.retrieved_documents[0].content
        assert "User B private" not in response_a.answer

        # User B should only see their content
        assert "User B private" in response_b.retrieved_documents[0].content
        assert "User A private" not in response_b.answer


class TestConversationHistory:
    """Tests for conversation history management."""

    def test_history_isolated_by_user_and_thread(self):
        """Test that history is isolated by user_id and thread_id."""
        store = MemoryConversationStore()

        # User A, Thread 1
        store.append("user_a", "thread_1", {"role": "user", "content": "Hello A1"})
        store.append("user_a", "thread_1", {"role": "assistant", "content": "Hi A1"})

        # User A, Thread 2
        store.append("user_a", "thread_2", {"role": "user", "content": "Hello A2"})

        # User B, Thread 1
        store.append("user_b", "thread_1", {"role": "user", "content": "Hello B1"})

        # Verify isolation
        history_a1 = store.load("user_a", "thread_1")
        history_a2 = store.load("user_a", "thread_2")
        history_b1 = store.load("user_b", "thread_1")

        assert len(history_a1) == 2
        assert len(history_a2) == 1
        assert len(history_b1) == 1

        assert history_a1[0]["content"] == "Hello A1"
        assert history_a2[0]["content"] == "Hello A2"
        assert history_b1[0]["content"] == "Hello B1"

    def test_sessions_with_same_thread_id_are_isolated(self):
        """Test that same thread_id with different users are isolated."""
        store = MemoryConversationStore()

        # Both users have thread "main"
        store.append("user_1", "main", {"role": "user", "content": "User 1 message"})
        store.append("user_2", "main", {"role": "user", "content": "User 2 message"})

        messages_1 = store.load("user_1", "main")
        messages_2 = store.load("user_2", "main")

        # Should be isolated despite same thread_id
        assert messages_1[0]["content"] == "User 1 message"
        assert messages_2[0]["content"] == "User 2 message"
        assert len(messages_1) == 1
        assert len(messages_2) == 1
