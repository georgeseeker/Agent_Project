"""
RAG tool for searching the knowledge base.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.domain.models import AgentContext
from app.domain.exceptions import ToolExecutionError
from app.services.rag_service import RagService

logger = get_logger(__name__)


def build_rag_tool(rag_service: RagService) -> Any:
    """
    Build a RAG search tool.

    Args:
        rag_service: RAG service for answering questions

    Returns:
        Configured tool function
    """

    def search_knowledge_base(
        query: str,
        context: AgentContext | None = None,
    ) -> dict:
        """
        Search the knowledge base for information.

        Use this tool when the user asks questions about:
        - Project documentation
        - Technical specifications
        - Private documents or files
        - Knowledge base articles
        - FAQ or guides

        Do NOT use this tool for:
        - Real-time weather queries
        - Current date/time
        - General conversation or greetings
        - Tasks requiring external APIs

        Args:
            query: The search query or question to answer
            context: Agent context (automatically injected)

        Returns:
            dict with answer, citations, and retrieved documents
        """
        logger.info(f"RAG tool called: query={query[:50]}...")

        try:
            # If context not injected (LangChain tool calling limitation), use a minimal context
            # Note: proper per-request injection would require tool wrapping at execution time
            if context is None:
                from app.domain.models import AgentContext
                from app.core.ids import new_user_id, new_thread_id, new_request_id
                context = AgentContext(
                    user_id="default",
                    thread_id="default",
                    request_id=new_request_id(),
                )
                logger.warning("RAG tool called without context; using default (isolation may be affected)")

            response = rag_service.answer(query, context)

            result = {
                "answer": response.answer,
                "has_evidence": not response.no_evidence,
                "no_evidence": response.no_evidence,
                "citations": [
                    {
                        "source": c.source,
                        "page": c.page,
                        "title": c.title,
                    }
                    for c in response.citations
                ],
            }

            return result

        except Exception as e:
            logger.error(f"RAG tool failed: {e}")
            raise ToolExecutionError(f"知识库搜索失败: {e}") from e

    # Attach metadata for tool registration
    search_knowledge_base.tool_name = "search_knowledge_base"
    search_knowledge_base.description = (
        "Search the knowledge base for information. "
        "Use for questions about documents, project knowledge, or private files. "
        "Do not use for weather, time, or general conversation."
    )

    return search_knowledge_base


# Alias for backward compatibility
def rag_summarize(query: str, context: AgentContext, rag_service: RagService) -> dict:
    """Backward compatibility alias for search_knowledge_base."""
    return build_rag_tool(rag_service)(query, context)
