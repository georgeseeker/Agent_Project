"""
Prompt loading utilities.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str, prompts_dir: Path | None = None) -> str:
    """
    Load a prompt template from file.

    Args:
        name: Prompt name (without .md extension)
        prompts_dir: Directory containing prompt files

    Returns:
        Prompt template string

    Raises:
        FileNotFoundError: If prompt file not found
    """
    prompts_path = prompts_dir or DEFAULT_PROMPTS_DIR
    prompt_file = prompts_path / f"{name}.md"

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt not found: {prompt_file}")

    content = prompt_file.read_text(encoding="utf-8")

    # Remove frontmatter comments
    lines = content.split("\n")
    if lines and lines[0].strip().startswith("<!--"):
        # Remove frontmatter
        cleaned_lines = []
        in_frontmatter = True
        for line in lines:
            if in_frontmatter:
                if "-->" in line:
                    in_frontmatter = False
                continue
            cleaned_lines.append(line)
        content = "\n".join(cleaned_lines)

    return content.strip()


def load_prompt_with_context(name: str, context: dict[str, Any]) -> str:
    """
    Load a prompt and fill in context variables.

    Args:
        name: Prompt name
        context: Context variables for template

    Returns:
        Filled prompt string
    """
    template = load_prompt(name)

    # Simple variable substitution
    for key, value in context.items():
        template = template.replace(f"{{{key}}}", str(value))

    return template


def list_prompts(prompts_dir: Path | None = None) -> list[str]:
    """
    List available prompts.

    Args:
        prompts_dir: Directory containing prompt files

    Returns:
        List of prompt names
    """
    prompts_path = prompts_dir or DEFAULT_PROMPTS_DIR
    return [p.stem for p in prompts_path.glob("*.md")]
