"""
Security utilities for the Agent application.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def sanitize_path(path: str, allowed_dirs: list[str] | None = None) -> Path:
    """
    Validate and sanitize a file path to prevent path traversal.

    Args:
        path: Path to validate
        allowed_dirs: List of allowed directory prefixes

    Returns:
        Resolved Path object

    Raises:
        ValueError: If path is invalid or not in allowed directories
    """
    # Resolve to absolute path
    try:
        resolved = Path(path).resolve()
    except (ValueError, OSError) as e:
        raise ValueError(f"Invalid path: {path}") from e

    # Check for path traversal attempts
    if ".." in Path(path).parts:
        raise ValueError(f"Path traversal detected: {path}")

    # If allowed_dirs specified, verify path is within them
    if allowed_dirs:
        is_allowed = False
        for allowed in allowed_dirs:
            allowed_resolved = Path(allowed).resolve()
            try:
                resolved.relative_to(allowed_resolved)
                is_allowed = True
                break
            except ValueError:
                continue

        if not is_allowed:
            raise ValueError(f"Path not in allowed directories: {path}")

    return resolved


def validate_file_extension(path: str, allowed_extensions: list[str]) -> bool:
    """
    Check if file has an allowed extension.

    Args:
        path: File path to check
        allowed_extensions: List of allowed extensions (e.g., ['.txt', '.md', '.pdf'])

    Returns:
        True if extension is allowed
    """
    ext = Path(path).suffix.lower()
    return ext in [e.lower() for e in allowed_extensions]


def sanitize_output(value: str) -> str:
    """
    Sanitize output to prevent information leakage.

    Args:
        value: Output value to sanitize

    Returns:
        Sanitized value
    """
    # Remove potential paths
    value = re.sub(r'[A-Za-z]:\\[^\s]+', '[path]', value)
    value = re.sub(r'/[^\s]+', '[path]', value)

    # Remove API keys
    value = re.sub(r'(api[_-]?key|secret|password)\s*[=:]\s*["\']?[\w\-]+["\']?',
                   r'\1=[REDACTED]', value, flags=re.IGNORECASE)

    return value


def mask_sensitive_data(data: str, sensitive_patterns: list[str] | None = None) -> str:
    """
    Mask sensitive data patterns in logs.

    Args:
        data: Data to mask
        sensitive_patterns: Additional regex patterns to mask

    Returns:
        Masked data
    """
    patterns = [
        (r'openai[-_]?api[-_]?key["\s:=]+["\']?[\w\-]+["\']?', 'OPENAI_API_KEY=[REDACTED]'),
        (r'weather[-_]?api[-_]?key["\s:=]+["\']?[\w\-]+["\']?', 'WEATHER_API_KEY=[REDACTED]'),
        (r'bearer\s+[\w\-]+', 'Bearer [REDACTED]'),
        (r'password["\s:=]+["\']?[^\s"\']+["\']?', 'password=[REDACTED]'),
    ]

    if sensitive_patterns:
        patterns.extend(sensitive_patterns)

    result = data
    for pattern, replacement in patterns:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)

    return result
