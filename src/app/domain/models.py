"""
Domain models for the Agent application.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class AgentContext:
    """Runtime context for agent execution."""
    user_id: str
    thread_id: str
    request_id: str
    tenant_id: str | None = None
    location: str | None = None
    locale: str = "zh-CN"
    timezone_name: str = "Asia/Shanghai"
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)


class RetrievedDocument(BaseModel):
    """Document retrieved from vector store."""
    content: str
    source: str
    document_id: str
    chunk_id: str
    score: float | None = None
    page: int | None = None
    title: str | None = None
    metadata: dict = Field(default_factory=dict)


class Citation(BaseModel):
    """Citation reference for RAG response."""
    source: str
    document_id: str
    chunk_id: str
    page: int | None = None
    title: str | None = None


class RagResponse(BaseModel):
    """Structured RAG response with citations."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)
    no_evidence: bool = False


class IndexResult(BaseModel):
    """Result of document indexing."""
    document_id: str
    chunks_indexed: int
    skipped: bool = False
    reason: str | None = None


class WeatherData(BaseModel):
    """Structured weather information."""
    location: str
    condition: str
    temperature_c: float
    feels_like_c: float
    source: str
    observed_at: str
