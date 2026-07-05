"""
Application bootstrap and dependency injection container.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

from app.core.config import AppSettings, load_settings
from app.core.logging import setup_logging, get_logger
from app.infrastructure.models import ModelProvider
from app.infrastructure.vector_store import VectorStoreAdapter
from app.infrastructure.weather import WeatherClient
from app.infrastructure.files import DocumentLoader
from app.infrastructure.conversation import build_conversation_store
from app.services.rag_service import RagService
from app.services.document_index_service import DocumentIndexService, TextSplitter
from app.agent.react_agent import ReactAgent
from app.tools.tool_registry import ToolRegistry
from app.prompts import load_prompt

logger = get_logger(__name__)


@dataclass
class AppContainer:
    """
    Application container holding all dependencies.

    Built once at startup and cached.
    """
    settings: AppSettings
    agent: ReactAgent
    rag_service: RagService | None = None
    document_index_service: DocumentIndexService | None = None


def build_container(enable_knowledge_base: bool = False) -> AppContainer:
    """
    Build the application container with all dependencies.

    Args:
        enable_knowledge_base: Whether to enable knowledge base features

    Returns:
        Configured AppContainer
    """
    # Load settings
    settings = load_settings()
    settings.enable_knowledge_base = enable_knowledge_base

    # Setup logging
    setup_logging(settings.log_level)
    logger.info(f"Building container: env={settings.app_env}, knowledge_base={settings.enable_knowledge_base}")

    # Step 1: Create model provider
    model_provider = ModelProvider(settings)

    # Step 2: Create chat model
    chat_model = model_provider.create_chat_model()
    logger.info("Chat model created")

    # Initialize optional components
    rag_service = None
    document_index_service = None

    # Step 3: Create knowledge base components only if enabled
    if settings.enable_knowledge_base:
        logger.info("Knowledge base enabled, creating embedding model and vector store")

        # Create embedding model
        embedding_model = model_provider.create_embedding_model()

        # Build vector store
        vector_store = _build_vector_store(settings)
        logger.info(f"Vector store created: {settings.vector_store_provider}")

        # Create retriever adapter
        retriever = VectorStoreAdapter(
            vector_store=vector_store,
            settings=settings,
        )

        # Load RAG prompt
        rag_prompt = load_prompt("rag_answer")

        # Create RAG service
        rag_service = RagService(
            retriever=retriever,
            model=chat_model,
            prompt_template=rag_prompt,
            top_k=settings.retrieval_top_k,
        )

        # Create document index service
        document_loader = DocumentLoader()
        text_splitter = TextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        document_index_service = DocumentIndexService(
            retriever=retriever,
            loader=document_loader,
            splitter=text_splitter,
            embedding_model=embedding_model,
            settings=settings,
        )
        logger.info("Knowledge base components created")
    else:
        logger.info("Knowledge base disabled, skipping embedding/vector store")

    # Step 4: Create weather client (optional)
    weather_client = None
    if settings.weather_api_key:
        weather_client = WeatherClient(settings)
        logger.info("Weather client created")

    # Step 5: Build tools via registry
    tool_registry = ToolRegistry(
        rag_service=rag_service,
        weather_client=weather_client,
        enable_external_data=False,
    )
    tools = tool_registry.build()
    logger.info(f"Tools registered: {len(tools)}")

    # Step 6: Load system prompt
    system_prompt = load_prompt("agent_system")

    # Step 7: Create conversation store
    conversation_store = build_conversation_store(settings)

    # Step 8: Create agent
    agent = ReactAgent(
        model=chat_model,
        tools=tools,
        conversation_store=conversation_store,
        system_prompt=system_prompt,
        settings=settings,
    )
    logger.info("Agent created")

    # Step 9: Build and return container
    container = AppContainer(
        settings=settings,
        agent=agent,
        rag_service=rag_service,
        document_index_service=document_index_service,
    )

    logger.info("Container build complete")
    return container


def _build_vector_store(settings: AppSettings) -> Any:
    """Build the vector store based on settings."""
    provider = settings.vector_store_provider.lower()

    if provider == "chroma":
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            db_path = Path(settings.vector_store_path)
            db_path.mkdir(parents=True, exist_ok=True)

            client = chromadb.PersistentClient(
                path=str(db_path),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )
            return client

        except ImportError:
            logger.warning("ChromaDB not installed")
            raise

    else:
        logger.warning(f"Unknown vector store provider: {provider}")
        raise ValueError(f"Unsupported vector store provider: {provider}")
