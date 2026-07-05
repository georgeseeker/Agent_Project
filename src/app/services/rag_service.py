"""
RAG (Retrieval-Augmented Generation) service for question answering with citations.
"""
from __future__ import annotations

from typing import Any, Sequence

from app.core.logging import get_logger
from app.domain.exceptions import RetrievalError, ModelProviderError
from app.domain.models import (
    AgentContext,
    Citation,
    RagResponse,
    RetrievedDocument,
)
from app.domain.ports import RetrieverPort

logger = get_logger(__name__)

NO_EVIDENCE_MESSAGE = "当前知识库中没有足够证据回答该问题。"


class RagService:
    """
    RAG service for answering questions with retrieved documents.

    Provides structured responses with citations from source documents.
    """

    def __init__(
        self,
        retriever: RetrieverPort,
        model: Any,
        prompt_template: str,
        *,
        top_k: int = 5,
    ):
        """
        Initialize the RAG service.

        Args:
            retriever: Document retriever implementation
            model: Chat model for generating answers
            prompt_template: Prompt template for RAG questions
            top_k: Number of documents to retrieve
        """
        self._retriever = retriever
        self._model = model
        self._prompt_template = prompt_template
        self._top_k = top_k

    def answer(
        self,
        query: str,
        context: AgentContext,
    ) -> RagResponse:
        """
        Answer a question using retrieved documents.

        Args:
            query: User question
            context: Agent context with user/tenant info

        Returns:
            RagResponse with answer and citations
        """
        logger.debug(f"RAG answer for query: {query[:50]}...")

        # Step 1: Retrieve relevant documents
        try:
            documents = list(self._retriever.retrieve(
                query=query,
                user_id=context.user_id,
                tenant_id=context.tenant_id,
                top_k=self._top_k,
            ))
        except RetrievalError as e:
            logger.error(f"Retrieval failed: {e}")
            return RagResponse(
                answer="检索文档时出现错误，请稍后重试。",
                citations=[],
                retrieved_documents=[],
                no_evidence=True,
            )

        # Step 2: Check if we have any evidence
        if not documents:
            logger.info("No documents retrieved, returning no_evidence response")
            return RagResponse(
                answer=NO_EVIDENCE_MESSAGE,
                citations=[],
                retrieved_documents=[],
                no_evidence=True,
            )

        # Step 3: Build context from documents
        context_text = self._build_context(documents)

        # Step 4: Generate answer using the model
        try:
            answer = self._generate_answer(query, context_text)
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return RagResponse(
                answer="生成回答时出现错误，请稍后重试。",
                citations=[],
                retrieved_documents=documents,
                no_evidence=False,
            )

        # Step 5: Build citations from document metadata
        citations = self._build_citations(documents)

        return RagResponse(
            answer=answer,
            citations=citations,
            retrieved_documents=documents,
            no_evidence=False,
        )

    def _build_context(self, documents: Sequence[RetrievedDocument]) -> str:
        """
        Build context text from retrieved documents.

        Args:
            documents: Retrieved documents

        Returns:
            Formatted context string
        """
        context_parts = []
        for i, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source", doc.source)
            page = doc.metadata.get("page")
            page_info = f"，第 {page} 页" if page else ""

            context_parts.append(
                f"[{i}] {source}{page_info}:\n{doc.content}"
            )

        return "\n\n".join(context_parts)

    def _generate_answer(self, query: str, context: str) -> str:
        """
        Generate an answer using the chat model.

        Args:
            query: User question
            context: Retrieved document context

        Returns:
            Generated answer text
        """
        # Fill in the prompt template
        prompt = self._prompt_template.format(
            question=query,
            context=context,
        )

        # Invoke the model
        if hasattr(self._model, "invoke"):
            response = self._model.invoke(prompt)
            if hasattr(response, "content"):
                return response.content
            return str(response)
        elif hasattr(self._model, "__call__"):
            response = self._model(prompt)
            if hasattr(response, "content"):
                return response.content
            return str(response)
        else:
            raise ModelProviderError("Model must have invoke() or __call__() method")

    def _build_citations(
        self,
        documents: Sequence[RetrievedDocument],
    ) -> list[Citation]:
        """
        Build citations from document metadata.

        Citations are generated from metadata, NOT from model output.

        Args:
            documents: Retrieved documents

        Returns:
            List of Citation objects
        """
        citations = []
        for doc in documents:
            citations.append(Citation(
                source=doc.source,
                document_id=doc.document_id,
                chunk_id=doc.chunk_id,
                page=doc.page,
                title=doc.title,
            ))
        return citations
