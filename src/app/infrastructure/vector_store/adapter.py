"""
Vector store adapter implementing the RetrieverPort interface.
"""
from __future__ import annotations

from typing import Any, Sequence

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.domain.exceptions import RetrievalError
from app.domain.models import RetrievedDocument
from app.domain.ports import RetrieverPort

logger = get_logger(__name__)


class VectorStoreAdapter(RetrieverPort):
    """
    Adapter for vector store operations.

    Wraps the underlying vector store implementation and provides
    a consistent interface for retrieval with user/tenant filtering.
    """

    def __init__(
        self,
        vector_store: Any,
        settings: AppSettings,
    ):
        """
        Initialize the vector store adapter.

        Args:
            vector_store: Underlying vector store instance (e.g., Chroma client)
            settings: Application settings
        """
        self._vector_store = vector_store
        self._settings = settings
        self._collection = None

    def _get_collection(self) -> Any:
        """Get or create the collection."""
        if self._collection is None:
            try:
                # For Chroma
                if hasattr(self._vector_store, "get_or_create_collection"):
                    self._collection = self._vector_store.get_or_create_collection(
                        name=self._settings.collection_name,
                        metadata={"description": "Agent documents"},
                    )
                else:
                    self._collection = self._vector_store
            except Exception as e:
                raise RetrievalError(f"Failed to get collection: {e}") from e
        return self._collection

    def retrieve(
        self,
        query: str,
        *,
        user_id: str,
        tenant_id: str | None,
        top_k: int,
    ) -> Sequence[RetrievedDocument]:
        """
        Retrieve documents for a query with user/tenant filtering.

        Args:
            query: Search query
            user_id: User identifier for permission filtering
            tenant_id: Tenant identifier for permission filtering
            top_k: Maximum number of results

        Returns:
            List of retrieved documents

        Raises:
            RetrievalError: If retrieval fails
        """
        logger.debug(f"Retrieving documents: query={query[:50]}..., user_id={user_id[:10]}...")

        try:
            collection = self._get_collection()

            # Build filter for user/tenant isolation
            filter_conditions = self._build_filter(user_id, tenant_id)

            # Perform similarity search
            if hasattr(collection, "query"):
                results = collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    where=filter_conditions if filter_conditions else None,
                    include=["documents", "metadatas", "distances"],
                )
                return self._parse_results(results)
            else:
                # Fallback for simpler implementations
                results = collection.similarity_search(
                    query,
                    k=top_k,
                    filter=filter_conditions if filter_conditions else None,
                )
                return self._parse_langchain_results(results)

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            raise RetrievalError(f"Document retrieval failed: {e}") from e

    def _build_filter(self, user_id: str, tenant_id: str | None) -> dict | None:
        """
        Build filter conditions for user/tenant isolation.

        Access is granted if:
        - document belongs to the user (user_id match)
        - OR document belongs to the same tenant (tenant_id match)
        - OR document is public (visibility == 'public')
        """
        conditions = {
            "$or": [
                {"user_id": user_id},
                {"visibility": "public"},
            ]
        }

        if tenant_id:
            conditions["$or"].append({"tenant_id": tenant_id})

        return conditions

    def _parse_results(self, results: dict) -> list[RetrievedDocument]:
        """Parse query results into RetrievedDocument objects."""
        documents = []
        ids = results.get("ids", [[]])[0] if results.get("ids") else []
        docs = results.get("documents", [[]])[0] if results.get("documents") else []
        metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        for i, (doc_id, content, metadata, distance) in enumerate(zip(ids, docs, metadatas, distances)):
            # Apply score threshold if configured
            if self._settings.retrieval_score_threshold is not None:
                # Convert distance to similarity score (lower distance = higher similarity)
                score = 1.0 - distance if distance is not None else None
                if score is not None and score < self._settings.retrieval_score_threshold:
                    continue

            # Parse chunk_id from document_id
            chunk_id = metadata.get("chunk_id", doc_id)
            document_id = metadata.get("document_id", doc_id)

            documents.append(RetrievedDocument(
                content=content,
                source=metadata.get("source", "unknown"),
                document_id=document_id,
                chunk_id=chunk_id,
                score=1.0 - distance if distance is not None else None,
                page=metadata.get("page"),
                title=metadata.get("title"),
                metadata=metadata,
            ))

        return documents

    def _parse_langchain_results(self, results: list) -> list[RetrievedDocument]:
        """Parse LangChain-style results into RetrievedDocument objects."""
        documents = []

        for doc in results[: self._settings.retrieval_top_k]:
            metadata = doc.metadata if hasattr(doc, "metadata") else {}
            documents.append(RetrievedDocument(
                content=doc.page_content if hasattr(doc, "page_content") else str(doc),
                source=metadata.get("source", "unknown"),
                document_id=metadata.get("document_id", "unknown"),
                chunk_id=metadata.get("chunk_id", "unknown"),
                page=metadata.get("page"),
                title=metadata.get("title"),
                metadata=metadata,
            ))

        return documents

    def upsert(
        self,
        documents: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """
        Insert or update documents in the vector store.

        Args:
            documents: List of document dicts with 'id', 'content', 'metadata'
            embeddings: List of embedding vectors
        """
        try:
            collection = self._get_collection()

            ids = [doc["id"] for doc in documents]
            contents = [doc["content"] for doc in documents]
            metadatas = [doc["metadata"] for doc in documents]

            if hasattr(collection, "upsert"):
                collection.upsert(
                    ids=ids,
                    documents=contents,
                    metadatas=metadatas,
                    embeddings=embeddings,
                )
            logger.info(f"Upserted {len(documents)} documents")

        except Exception as e:
            raise RetrievalError(f"Failed to upsert documents: {e}") from e

    def delete(self, document_ids: list[str]) -> None:
        """
        Delete documents from the vector store.

        Args:
            document_ids: List of document IDs to delete
        """
        try:
            collection = self._get_collection()

            if hasattr(collection, "delete"):
                collection.delete(ids=document_ids)

            logger.info(f"Deleted {len(document_ids)} documents")

        except Exception as e:
            raise RetrievalError(f"Failed to delete documents: {e}") from e

    def delete_by_document_id(self, document_id: str) -> None:
        """
        Delete all chunks belonging to a document.

        Args:
            document_id: Document identifier
        """
        try:
            collection = self._get_collection()

            if hasattr(collection, "delete"):
                collection.delete(where={"document_id": document_id})

            logger.info(f"Deleted all chunks for document: {document_id}")

        except Exception as e:
            raise RetrievalError(f"Failed to delete document chunks: {e}") from e
