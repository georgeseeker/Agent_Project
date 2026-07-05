"""
ID generation utilities for request, thread, and user tracking.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone


def new_request_id() -> str:
    """Generate a unique request ID for tracing."""
    return f"req_{uuid.uuid4().hex[:16]}"


def new_thread_id() -> str:
    """Generate a new thread ID for conversation threads."""
    return f"th_{uuid.uuid4().hex[:16]}"


def new_user_id() -> str:
    """Generate a new user ID."""
    return f"usr_{uuid.uuid4().hex[:16]}"


def new_document_id(tenant_id: str, user_id: str, canonical_path: str, content_hash: str) -> str:
    """
    Generate a deterministic document ID from metadata.

    Args:
        tenant_id: Tenant identifier
        user_id: User identifier
        canonical_path: Normalized file path
        content_hash: Hash of document content

    Returns:
        SHA256-based document ID
    """
    import hashlib
    composite = f"{tenant_id}:{user_id}:{canonical_path}:{content_hash}"
    return hashlib.sha256(composite.encode()).hexdigest()


def new_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate a chunk ID from document ID and index."""
    import hashlib
    composite = f"{document_id}:{chunk_index}"
    return hashlib.sha256(composite.encode()).hexdigest()[:24]


def content_hash(text: str) -> str:
    """Compute SHA256 hash of text content."""
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def timestamp_now() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def hash_user_id(user_id: str) -> str:
    """
    Create a truncated hash of user ID for logging (privacy-safe).

    Args:
        user_id: Full user ID

    Returns:
        First 12 characters of SHA256 hash
    """
    import hashlib
    return hashlib.sha256(user_id.encode()).hexdigest()[:12]
