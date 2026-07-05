"""Tests for infrastructure components."""
import pytest
from pathlib import Path

from app.infrastructure.conversation import MemoryConversationStore, build_conversation_store
from app.infrastructure.files import DocumentLoader, ALLOWED_EXTENSIONS
from app.services.document_index_service import TextSplitter


class TestMemoryConversationStore:
    """Tests for MemoryConversationStore."""

    def test_append_and_load(self):
        """Test appending and loading messages."""
        store = MemoryConversationStore()

        store.append("user1", "thread1", {"role": "user", "content": "Hello"})
        store.append("user1", "thread1", {"role": "assistant", "content": "Hi!"})

        messages = store.load("user1", "thread1")

        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_user_isolation(self):
        """Test that different users have isolated storage."""
        store = MemoryConversationStore()

        store.append("user1", "thread1", {"role": "user", "content": "User 1 message"})
        store.append("user2", "thread1", {"role": "user", "content": "User 2 message"})

        messages_user1 = store.load("user1", "thread1")
        messages_user2 = store.load("user2", "thread1")

        assert len(messages_user1) == 1
        assert len(messages_user2) == 1
        assert messages_user1[0]["content"] == "User 1 message"
        assert messages_user2[0]["content"] == "User 2 message"

    def test_thread_isolation(self):
        """Test that different threads have isolated storage."""
        store = MemoryConversationStore()

        store.append("user1", "thread1", {"role": "user", "content": "Thread 1"})
        store.append("user1", "thread2", {"role": "user", "content": "Thread 2"})

        messages1 = store.load("user1", "thread1")
        messages2 = store.load("user1", "thread2")

        assert len(messages1) == 1
        assert len(messages2) == 1
        assert messages1[0]["content"] == "Thread 1"
        assert messages2[0]["content"] == "Thread 2"

    def test_clear_history(self):
        """Test clearing conversation history."""
        store = MemoryConversationStore()

        store.append("user1", "thread1", {"role": "user", "content": "Hello"})
        store.clear("user1", "thread1")

        messages = store.load("user1", "thread1")
        assert len(messages) == 0


class TestTextSplitter:
    """Tests for TextSplitter."""

    def test_split_text(self):
        """Test basic text splitting."""
        splitter = TextSplitter(chunk_size=100, chunk_overlap=20)

        long_text = "A" * 300  # 300 characters
        chunks = splitter.split_text(long_text, {"source": "test.txt"})

        assert len(chunks) > 1
        assert chunks[0]["chunk_index"] == 0
        assert chunks[1]["chunk_index"] == 1

    def test_split_preserves_metadata(self):
        """Test that metadata is preserved in chunks."""
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)

        chunks = splitter.split_text("Test content", {"source": "test.txt", "title": "Test"})

        for chunk in chunks:
            assert chunk["metadata"]["source"] == "test.txt"
            assert chunk["metadata"]["title"] == "Test"

    def test_empty_text_returns_empty(self):
        """Test that empty text returns no chunks."""
        splitter = TextSplitter()

        chunks = splitter.split_text("", {"source": "test.txt"})
        assert len(chunks) == 0

        chunks = splitter.split_text("   ", {"source": "test.txt"})
        assert len(chunks) == 0


class TestDocumentLoader:
    """Tests for DocumentLoader."""

    def test_allowed_extensions(self):
        """Test that allowed extensions are defined."""
        assert ".txt" in ALLOWED_EXTENSIONS
        assert ".md" in ALLOWED_EXTENSIONS
        assert ".pdf" in ALLOWED_EXTENSIONS

    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises error."""
        loader = DocumentLoader()

        with pytest.raises(Exception):  # IndexingError
            loader.load("/nonexistent/file.txt")

    def test_load_unsupported_extension(self):
        """Test loading unsupported file type raises error."""
        loader = DocumentLoader()

        with pytest.raises(Exception):  # ValidationError
            loader.load("/path/to/file.exe")
