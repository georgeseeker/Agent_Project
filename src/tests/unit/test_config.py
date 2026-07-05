"""Tests for configuration."""
import pytest
import os

from app.core.config import AppSettings, load_settings
from app.domain.exceptions import ConfigurationError


class TestAppSettings:
    """Tests for AppSettings."""

    def test_default_values(self):
        """Test default values are set correctly."""
        settings = AppSettings()

        assert settings.app_env == "local"
        assert settings.log_level == "INFO"
        assert settings.chat_model == "gpt-4o-mini"
        assert settings.chat_temperature == 0.0
        assert settings.retrieval_top_k == 5
        assert settings.chunk_size == 800
        assert settings.chunk_overlap == 120

    def test_custom_values(self):
        """Test custom values are set correctly."""
        settings = AppSettings(
            app_env="prod",
            chat_model="gpt-4o",
            chat_temperature=0.7,
            retrieval_top_k=10,
        )

        assert settings.app_env == "prod"
        assert settings.chat_model == "gpt-4o"
        assert settings.chat_temperature == 0.7
        assert settings.retrieval_top_k == 10

    def test_immutable(self):
        """Test that settings are immutable."""
        settings = AppSettings()

        with pytest.raises(Exception):  # frozen dataclass
            settings.chat_model = "gpt-5"


class TestLoadSettings:
    """Tests for load_settings function."""

    def test_missing_api_key_raises_error(self):
        """Test that missing required API key raises error."""
        # Clear any existing env vars
        env_keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
        old_vals = {k: os.environ.pop(k, None) for k in env_keys}

        try:
            with pytest.raises(ConfigurationError) as exc_info:
                load_settings()

            assert "OPENAI_API_KEY" in str(exc_info.value)
        finally:
            # Restore env vars
            for k, v in old_vals.items():
                if v is not None:
                    os.environ[k] = v

    def test_valid_config_loads(self):
        """Test that valid configuration loads successfully."""
        os.environ["OPENAI_API_KEY"] = "test-key-123"
        os.environ["APP_ENV"] = "test"

        try:
            settings = load_settings()

            assert settings.app_env == "test"
            assert settings.chat_provider == "openai"
        finally:
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("APP_ENV", None)

    def test_invalid_chunk_size_raises_error(self):
        """Test that invalid chunk size raises error."""
        os.environ["OPENAI_API_KEY"] = "test-key"
        os.environ["CHUNK_SIZE"] = "-100"

        try:
            with pytest.raises(ConfigurationError) as exc_info:
                load_settings()

            assert "CHUNK_SIZE" in str(exc_info.value)
        finally:
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("CHUNK_SIZE", None)

    def test_temperature_range_validation(self):
        """Test that temperature range is validated."""
        os.environ["OPENAI_API_KEY"] = "test-key"
        os.environ["CHAT_TEMPERATURE"] = "5.0"  # Invalid: > 2.0

        try:
            with pytest.raises(ConfigurationError) as exc_info:
                load_settings()

            assert "CHAT_TEMPERATURE" in str(exc_info.value)
        finally:
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("CHAT_TEMPERATURE", None)
