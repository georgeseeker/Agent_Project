"""
Conversation store for persisting chat history.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.domain.exceptions import ConversationStoreError
from app.domain.ports import ConversationStorePort

logger = get_logger(__name__)


class MemoryConversationStore(ConversationStorePort):
    """
    In-memory conversation store for development/testing.

    Messages are stored in memory and lost on application restart.
    """

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def _make_key(self, user_id: str, thread_id: str) -> str:
        """Create a storage key from user and thread IDs."""
        return f"{user_id}:{thread_id}"

    def load(self, user_id: str, thread_id: str) -> list[dict]:
        """
        Load conversation history for a user and thread.

        Args:
            user_id: User identifier
            thread_id: Thread identifier

        Returns:
            List of message dicts
        """
        key = self._make_key(user_id, thread_id)
        return self._store.get(key, [])

    def append(self, user_id: str, thread_id: str, message: dict) -> None:
        """
        Append a message to conversation history.

        Args:
            user_id: User identifier
            thread_id: Thread identifier
            message: Message dict with 'role' and 'content'
        """
        key = self._make_key(user_id, thread_id)

        if key not in self._store:
            self._store[key] = []

        self._store[key].append(message)
        logger.debug(f"Appended message to {key}: {len(self._store[key])} total")

    def clear(self, user_id: str, thread_id: str) -> None:
        """
        Clear conversation history for a user and thread.

        Args:
            user_id: User identifier
            thread_id: Thread identifier
        """
        key = self._make_key(user_id, thread_id)
        if key in self._store:
            del self._store[key]
            logger.debug(f"Cleared conversation: {key}")

    def get_all_threads(self, user_id: str) -> list[str]:
        """
        Get all thread IDs for a user.

        Args:
            user_id: User identifier

        Returns:
            List of thread IDs
        """
        prefix = f"{user_id}:"
        return [k[len(prefix):] for k in self._store.keys() if k.startswith(prefix)]


class SQLiteConversationStore(ConversationStorePort):
    """
    SQLite-based conversation store for persistence.

    Requires sqlite3 from Python standard library.
    """

    def __init__(self, db_path: str = ".data/conversations.db"):
        import sqlite3
        self._conn: sqlite3.Connection | None = None
        self._db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initialize the database schema."""
        import sqlite3
        import os

        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_user_thread
            ON messages(user_id, thread_id)
        """)
        self._conn.commit()

    def load(self, user_id: str, thread_id: str) -> list[dict]:
        """Load conversation history."""
        if not self._conn:
            raise ConversationStoreError("Database not connected")

        cursor = self._conn.execute(
            "SELECT role, content FROM messages WHERE user_id = ? AND thread_id = ? ORDER BY created_at",
            (user_id, thread_id)
        )
        return [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]

    def append(self, user_id: str, thread_id: str, message: dict) -> None:
        """Append a message."""
        if not self._conn:
            raise ConversationStoreError("Database not connected")

        self._conn.execute(
            "INSERT INTO messages (user_id, thread_id, role, content) VALUES (?, ?, ?, ?)",
            (user_id, thread_id, message.get("role", "user"), message.get("content", ""))
        )
        self._conn.commit()

    def clear(self, user_id: str, thread_id: str) -> None:
        """Clear conversation history."""
        if not self._conn:
            raise ConversationStoreError("Database not connected")

        self._conn.execute(
            "DELETE FROM messages WHERE user_id = ? AND thread_id = ?",
            (user_id, thread_id)
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None


def build_conversation_store(settings: Any) -> ConversationStorePort:
    """
    Build a conversation store based on settings.

    Args:
        settings: Application settings

    Returns:
        Configured conversation store instance
    """
    store_type = settings.conversation_store.lower()

    if store_type == "memory":
        return MemoryConversationStore()
    elif store_type == "sqlite":
        return SQLiteConversationStore()
    else:
        logger.warning(f"Unknown store type '{store_type}', using memory")
        return MemoryConversationStore()
