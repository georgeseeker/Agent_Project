"""
Application configuration using dataclasses.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.domain.exceptions import ConfigurationError


@dataclass
class AppSettings:
    """Immutable application settings loaded from environment variables."""
    app_env: Literal["local", "test", "prod"] = "local"
    log_level: str = "INFO"

    # Chat model settings
    chat_provider: str = "openai"
    chat_model: str = "gpt-4o-mini"
    chat_temperature: float = 0.0
    chat_timeout_seconds: float = 60.0
    chat_max_retries: int = 2

    # Embedding model settings
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"

    # Knowledge base (RAG) settings
    enable_knowledge_base: bool = False

    # Vector store settings
    vector_store_provider: str = "chroma"
    vector_store_path: str = ".data/vector_store"
    collection_name: str = "documents"

    # RAG settings
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5
    retrieval_score_threshold: float | None = None

    # Weather settings
    weather_api_key: str | None = None
    weather_timeout_seconds: float = 10.0

    # Feature flags
    enable_prompt_routing: bool = True
    enable_model_input_logging: bool = False
    enable_sensitive_data_logging: bool = False

    # Conversation store
    conversation_store: str = "memory"

    # Agent settings
    max_agent_steps: int = 12
    agent_timeout_seconds: float = 120.0
    max_same_tool_calls: int = 3


def load_settings() -> AppSettings:
    """Load settings from environment variables with validation."""
    errors: list[str] = []

    # App environment
    app_env = os.getenv("APP_ENV", "local")
    if app_env not in ("local", "test", "prod"):
        errors.append(f"APP_ENV must be 'local', 'test', or 'prod', got '{app_env}'")

    # Log level
    log_level = os.getenv("LOG_LEVEL", "INFO")
    if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        errors.append(f"LOG_LEVEL must be valid level, got '{log_level}'")

    # Chat settings
    chat_provider = os.getenv("CHAT_PROVIDER", "openai")
    chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    if not chat_model:
        errors.append("CHAT_MODEL is required")

    # API key validation
    if chat_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            errors.append("OPENAI_API_KEY is required for OpenAI provider")
    elif chat_provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            errors.append("DEEPSEEK_API_KEY is required for DeepSeek provider")

    # Embedding settings
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "openai")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if not embedding_model:
        errors.append("EMBEDDING_MODEL is required")

    # Vector store settings
    vector_store_provider = os.getenv("VECTOR_STORE_PROVIDER", "chroma")
    vector_store_path = os.getenv("VECTOR_STORE_PATH", ".data/vector_store")

    # RAG settings
    enable_knowledge_base = os.getenv("ENABLE_KNOWLEDGE_BASE", "false").lower() == "true"
    chunk_size_str = os.getenv("CHUNK_SIZE", "800")
    chunk_overlap_str = os.getenv("CHUNK_OVERLAP", "120")
    retrieval_top_k_str = os.getenv("RETRIEVAL_TOP_K", "5")
    retrieval_score_threshold_str = os.getenv("RETRIEVAL_SCORE_THRESHOLD", "")

    try:
        chunk_size = int(chunk_size_str)
        if chunk_size <= 0:
            errors.append(f"CHUNK_SIZE must be positive, got {chunk_size}")
    except ValueError:
        errors.append(f"CHUNK_SIZE must be integer, got '{chunk_size_str}'")

    try:
        chunk_overlap = int(chunk_overlap_str)
        if chunk_overlap < 0:
            errors.append(f"CHUNK_OVERLAP must be non-negative, got {chunk_overlap}")
    except ValueError:
        errors.append(f"CHUNK_OVERLAP must be integer, got '{chunk_overlap_str}'")

    try:
        retrieval_top_k = int(retrieval_top_k_str)
        if retrieval_top_k <= 0:
            errors.append(f"RETRIEVAL_TOP_K must be positive, got {retrieval_top_k}")
    except ValueError:
        errors.append(f"RETRIEVAL_TOP_K must be integer, got '{retrieval_top_k_str}'")

    retrieval_score_threshold: float | None = None
    if retrieval_score_threshold_str:
        try:
            retrieval_score_threshold = float(retrieval_score_threshold_str)
            if not (0 <= retrieval_score_threshold <= 1):
                errors.append(f"RETRIEVAL_SCORE_THRESHOLD must be 0-1, got {retrieval_score_threshold}")
        except ValueError:
            errors.append(f"RETRIEVAL_SCORE_THRESHOLD must be float, got '{retrieval_score_threshold_str}'")

    # Weather settings
    weather_api_key = os.getenv("WEATHER_API_KEY")
    weather_timeout_str = os.getenv("WEATHER_TIMEOUT_SECONDS", "10")
    try:
        weather_timeout_seconds = float(weather_timeout_str)
        if weather_timeout_seconds <= 0:
            errors.append(f"WEATHER_TIMEOUT_SECONDS must be positive, got {weather_timeout_seconds}")
    except ValueError:
        errors.append(f"WEATHER_TIMEOUT_SECONDS must be float, got '{weather_timeout_str}'")

    # Chat settings validation
    chat_temperature_str = os.getenv("CHAT_TEMPERATURE", "0")
    chat_timeout_seconds_str = os.getenv("CHAT_TIMEOUT_SECONDS", "60")
    chat_max_retries_str = os.getenv("CHAT_MAX_RETRIES", "2")

    try:
        chat_temperature = float(chat_temperature_str)
        if not (0 <= chat_temperature <= 2):
            errors.append(f"CHAT_TEMPERATURE must be 0-2, got {chat_temperature}")
    except ValueError:
        errors.append(f"CHAT_TEMPERATURE must be float, got '{chat_temperature_str}'")

    try:
        chat_timeout_seconds = float(chat_timeout_seconds_str)
        if chat_timeout_seconds <= 0:
            errors.append(f"CHAT_TIMEOUT_SECONDS must be positive, got {chat_timeout_seconds}")
    except ValueError:
        errors.append(f"CHAT_TIMEOUT_SECONDS must be float, got '{chat_timeout_seconds_str}'")

    try:
        chat_max_retries = int(chat_max_retries_str)
        if chat_max_retries < 0:
            errors.append(f"CHAT_MAX_RETRIES must be non-negative, got {chat_max_retries}")
    except ValueError:
        errors.append(f"CHAT_MAX_RETRIES must be integer, got '{chat_max_retries_str}'")

    # Agent settings
    max_agent_steps_str = os.getenv("MAX_AGENT_STEPS", "12")
    agent_timeout_seconds_str = os.getenv("AGENT_TIMEOUT_SECONDS", "120")
    max_same_tool_calls_str = os.getenv("MAX_SAME_TOOL_CALLS", "3")

    try:
        max_agent_steps = int(max_agent_steps_str)
        if max_agent_steps <= 0:
            errors.append(f"MAX_AGENT_STEPS must be positive, got {max_agent_steps}")
    except ValueError:
        errors.append(f"MAX_AGENT_STEPS must be integer, got '{max_agent_steps_str}'")

    try:
        agent_timeout_seconds = float(agent_timeout_seconds_str)
        if agent_timeout_seconds <= 0:
            errors.append(f"AGENT_TIMEOUT_SECONDS must be positive, got {agent_timeout_seconds}")
    except ValueError:
        errors.append(f"AGENT_TIMEOUT_SECONDS must be float, got '{agent_timeout_seconds_str}'")

    try:
        max_same_tool_calls = int(max_same_tool_calls_str)
        if max_same_tool_calls <= 0:
            errors.append(f"MAX_SAME_TOOL_CALLS must be positive, got {max_same_tool_calls}")
    except ValueError:
        errors.append(f"MAX_SAME_TOOL_CALLS must be integer, got '{max_same_tool_calls_str}'")

    # Raise errors if any
    if errors:
        raise ConfigurationError("Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))

    return AppSettings(
        app_env=app_env,
        log_level=log_level,
        chat_provider=chat_provider,
        chat_model=chat_model,
        chat_temperature=chat_temperature,
        chat_timeout_seconds=chat_timeout_seconds,
        chat_max_retries=chat_max_retries,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        vector_store_provider=vector_store_provider,
        vector_store_path=vector_store_path,
        collection_name=os.getenv("VECTOR_COLLECTION_NAME", "documents"),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_top_k=retrieval_top_k,
        retrieval_score_threshold=retrieval_score_threshold,
        weather_api_key=weather_api_key,
        weather_timeout_seconds=weather_timeout_seconds,
        enable_prompt_routing=os.getenv("ENABLE_PROMPT_ROUTING", "true").lower() == "true",
        enable_model_input_logging=os.getenv("ENABLE_MODEL_INPUT_LOGGING", "false").lower() == "true",
        enable_sensitive_data_logging=os.getenv("ENABLE_SENSITIVE_DATA_LOGGING", "false").lower() == "true",
        conversation_store=os.getenv("CONVERSATION_STORE", "memory"),
        max_agent_steps=max_agent_steps,
        agent_timeout_seconds=agent_timeout_seconds,
        max_same_tool_calls=max_same_tool_calls,
        enable_knowledge_base=enable_knowledge_base,
    )
