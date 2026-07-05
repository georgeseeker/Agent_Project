"""
External data tool for fetching data from external sources.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from app.core.logging import get_logger
from app.domain.models import AgentContext
from app.domain.exceptions import ToolExecutionError, ValidationError

logger = get_logger(__name__)

# Allowed domains for external data (whitelist)
ALLOWED_DOMAINS = [
    "api.github.com",
    "raw.githubusercontent.com",
    "huggingface.co",
]

# Max response size in bytes
MAX_RESPONSE_SIZE = 1024 * 1024  # 1MB


def build_external_data_tool() -> Any:
    """
    Build an external data fetch tool.

    This tool is intentionally restricted to:
    - Whitelisted domains only
    - GET requests only
    - Limited response size
    - No code execution
    - No file system access

    Returns:
        Configured tool function
    """

    def fetch_external_data(
        url: str,
        context: AgentContext,
    ) -> dict:
        """
        Fetch data from an external URL.

        This tool is for:
        - Reading public API documentation
        - Fetching data from whitelisted sources
        - Getting information from allowed domains

        This tool is NOT for:
        - Arbitrary URL access
        - Private APIs without authentication context
        - File system paths
        - Code execution

        Args:
            url: The URL to fetch data from
            context: Agent context (for logging)

        Returns:
            dict with fetched data or error
        """
        logger.info(f"External data fetch: url={url}")

        # Validate URL
        try:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https"):
                raise ValidationError("Only HTTP/HTTPS URLs are allowed")

            if parsed.netloc not in ALLOWED_DOMAINS:
                raise ValidationError(
                    f"Domain '{parsed.netloc}' is not in the allowed list: {ALLOWED_DOMAINS}"
                )
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"Invalid URL: {url}") from e

        try:
            import urllib.request

            req = urllib.request.Request(url, headers={"User-Agent": "AgentApp/1.0"})

            with urllib.request.urlopen(req, timeout=30) as response:
                content = response.read(MAX_RESPONSE_SIZE)
                content_type = response.headers.get("Content-Type", "")

                # Only accept text content
                if "text" not in content_type and "json" not in content_type:
                    return {
                        "success": False,
                        "error": f"Content type '{content_type}' not supported",
                        "url": url,
                    }

                text = content.decode("utf-8", errors="replace")

                return {
                    "success": True,
                    "content": text[:50000],  # Limit to first 50k chars
                    "content_type": content_type,
                    "url": url,
                }

        except Exception as e:
            logger.error(f"External fetch failed: {e}")
            raise ToolExecutionError(f"Failed to fetch data: {e}") from e

    # Attach metadata
    fetch_external_data.tool_name = "fetch_external_data"
    fetch_external_data.description = (
        "Fetch data from whitelisted external URLs. "
        f"Allowed domains: {', '.join(ALLOWED_DOMAINS)}. "
        "Use for reading public documentation or API data."
    )

    return fetch_external_data
