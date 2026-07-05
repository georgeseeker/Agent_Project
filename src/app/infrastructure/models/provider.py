"""
Model provider factory for creating chat and embedding models.
"""
from __future__ import annotations

import os
from typing import Any

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.domain.exceptions import ModelProviderError

logger = get_logger(__name__)


class ModelProvider:
    """Factory for creating model instances based on settings."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self._chat_model: Any = None
        self._embedding_model: Any = None

    def create_chat_model(self) -> Any:
        """
        Create and return a chat model instance.

        Returns:
            Configured chat model client

        Raises:
            ModelProviderError: If model creation fails
        """
        if self._chat_model is not None:
            return self._chat_model

        provider = self.settings.chat_provider.lower()
        logger.info(f"Creating chat model: provider={provider}, model={self.settings.chat_model}")

        try:
            if provider == "openai":
                self._chat_model = self._create_openai_chat_model()
            elif provider == "anthropic":
                self._chat_model = self._create_anthropic_chat_model()
            elif provider == "azure":
                self._chat_model = self._create_azure_chat_model()
            elif provider == "deepseek":
                self._chat_model = self._create_deepseek_chat_model()
            else:
                raise ModelProviderError(f"Unsupported chat provider: {provider}")

            return self._chat_model
        except Exception as e:
            raise ModelProviderError(f"Failed to create chat model: {e}") from e

    def _create_openai_chat_model(self) -> Any:
        """Create OpenAI chat model."""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise ModelProviderError("langchain-openai not installed") from e

        return ChatOpenAI(
            model=self.settings.chat_model,
            temperature=self.settings.chat_temperature,
            timeout=self.settings.chat_timeout_seconds,
            max_retries=self.settings.chat_max_retries,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    def _create_anthropic_chat_model(self) -> Any:
        """Create Anthropic chat model."""
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise ModelProviderError("langchain-anthropic not installed") from e

        return ChatAnthropic(
            model=self.settings.chat_model,
            temperature=self.settings.chat_temperature,
            timeout=self.settings.chat_timeout_seconds,
            max_retries=self.settings.chat_max_retries,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )

    def _create_azure_chat_model(self) -> Any:
        """Create Azure OpenAI chat model."""
        try:
            from langchain_openai import AzureChatOpenAI
        except ImportError as e:
            raise ModelProviderError("langchain-openai not installed") from e

        return AzureChatOpenAI(
            azure_deployment=self.settings.chat_model,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            temperature=self.settings.chat_temperature,
            timeout=self.settings.chat_timeout_seconds,
            max_retries=self.settings.chat_max_retries,
        )

    def _create_deepseek_chat_model(self) -> Any:
        """Create DeepSeek chat model."""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise ModelProviderError("langchain-openai not installed") from e

        return ChatOpenAI(
            model=self.settings.chat_model,  # 从配置读取
            temperature=self.settings.chat_temperature,
            timeout=self.settings.chat_timeout_seconds,
            max_retries=self.settings.chat_max_retries,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )

    def create_embedding_model(self) -> Any:
        """
        Create and return an embedding model instance.

        Returns:
            Configured embedding model client

        Raises:
            ModelProviderError: If model creation fails
        """
        if self._embedding_model is not None:
            return self._embedding_model

        provider = self.settings.embedding_provider.lower()
        logger.info(f"Creating embedding model: provider={provider}, model={self.settings.embedding_model}")

        try:
            if provider == "openai":
                self._embedding_model = self._create_openai_embedding_model()
            elif provider == "azure":
                self._embedding_model = self._create_azure_embedding_model()
            else:
                raise ModelProviderError(f"Unsupported embedding provider: {provider}")

            return self._embedding_model
        except Exception as e:
            raise ModelProviderError(f"Failed to create embedding model: {e}") from e

    def _create_openai_embedding_model(self) -> Any:
        """Create OpenAI embedding model."""
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as e:
            raise ModelProviderError("langchain-openai not installed") from e

        return OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    def _create_azure_embedding_model(self) -> Any:
        """Create Azure OpenAI embedding model."""
        try:
            from langchain_openai import AzureOpenAIEmbeddings
        except ImportError as e:
            raise ModelProviderError("langchain-openai not installed") from e

        return AzureOpenAIEmbeddings(
            azure_deployment=self.settings.embedding_model,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        )

    def reset(self) -> None:
        """Reset cached models (useful for testing)."""
        self._chat_model = None
        self._embedding_model = None
