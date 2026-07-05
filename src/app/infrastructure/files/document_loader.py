"""
Document loader for various file formats.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.core.security import validate_file_extension
from app.domain.exceptions import IndexingError, ValidationError
from app.domain.ports import DocumentLoaderPort

logger = get_logger(__name__)

ALLOWED_EXTENSIONS = [".txt", ".md", ".pdf", ".docx", ".html", ".csv"]


class DocumentLoader(DocumentLoaderPort):
    """
    Loader for documents from various file formats.

    Supports: .txt, .md, .pdf, .docx, .html, .csv
    """

    def __init__(self, allowed_dirs: list[str] | None = None):
        """
        Initialize the document loader.

        Args:
            allowed_dirs: List of allowed directory paths for file access
        """
        self._allowed_dirs = allowed_dirs or []

    def load(self, path: str) -> list[dict]:
        """
        Load a document from a file path.

        Args:
            path: Path to the document file

        Returns:
            List of document dicts with 'content', 'metadata'

        Raises:
            IndexingError: If file cannot be loaded
            ValidationError: If file extension is not supported
        """
        path_obj = Path(path)

        if not path_obj.exists():
            raise IndexingError(f"File not found: {path}")

        if not path_obj.is_file():
            raise IndexingError(f"Path is not a file: {path}")

        if not validate_file_extension(str(path), ALLOWED_EXTENSIONS):
            raise ValidationError(f"Unsupported file type: {path_obj.suffix}")

        ext = path_obj.suffix.lower()

        try:
            if ext == ".txt":
                return self._load_txt(path_obj)
            elif ext == ".md":
                return self._load_md(path_obj)
            elif ext == ".pdf":
                return self._load_pdf(path_obj)
            elif ext == ".docx":
                return self._load_docx(path_obj)
            elif ext == ".html":
                return self._load_html(path_obj)
            elif ext == ".csv":
                return self._load_csv(path_obj)
            else:
                raise ValidationError(f"Unsupported extension: {ext}")
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")
            raise IndexingError(f"Failed to load {path}: {e}") from e

    def _load_txt(self, path: Path) -> list[dict]:
        """Load plain text file."""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        return [{
            "content": content,
            "metadata": {
                "source": str(path),
                "title": path.stem,
                "page": None,
            }
        }]

    def _load_md(self, path: Path) -> list[dict]:
        """Load markdown file."""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        return [{
            "content": content,
            "metadata": {
                "source": str(path),
                "title": path.stem,
                "page": None,
            }
        }]

    def _load_pdf(self, path: Path) -> list[dict]:
        """Load PDF file with page extraction."""
        try:
            import pypdf
        except ImportError:
            logger.warning("pypdf not installed, using fallback PDF loading")
            return self._load_pdf_fallback(path)

        documents = []
        try:
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()
                    if text.strip():
                        documents.append({
                            "content": text,
                            "metadata": {
                                "source": str(path),
                                "title": path.stem,
                                "page": page_num,
                            }
                        })
        except Exception as e:
            raise IndexingError(f"PDF parsing failed: {e}") from e

        if not documents:
            raise IndexingError(f"PDF has no extractable text: {path}")

        return documents

    def _load_pdf_fallback(self, path: Path) -> list[dict]:
        """Fallback PDF loading without pypdf."""
        with open(path, "rb") as f:
            content = f.read()

        # Try to extract text between stream markers (basic approach)
        import re
        text_parts = re.findall(rb'BT.*?ET', content, re.DOTALL)

        if text_parts:
            full_text = " ".join(t.decode('latin-1', errors='ignore') for t in text_parts)
            return [{
                "content": full_text,
                "metadata": {
                    "source": str(path),
                    "title": path.stem,
                    "page": None,
                }
            }]

        raise IndexingError(f"No text extracted from PDF: {path}")

    def _load_docx(self, path: Path) -> list[dict]:
        """Load DOCX file."""
        try:
            from docx import Document
        except ImportError:
            raise IndexingError("python-docx not installed for .docx support")

        doc = Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

        return [{
            "content": "\n\n".join(paragraphs),
            "metadata": {
                "source": str(path),
                "title": path.stem,
                "page": None,
            }
        }]

    def _load_html(self, path: Path) -> list[dict]:
        """Load HTML file and extract text."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise IndexingError("beautifulsoup4 not installed for .html support")

        with open(path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        text = soup.get_text(separator="\n", strip=True)

        return [{
            "content": text,
            "metadata": {
                "source": str(path),
                "title": path.stem,
                "page": None,
            }
        }]

    def _load_csv(self, path: Path) -> list[dict]:
        """Load CSV file."""
        import csv

        rows = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(" | ".join(f"{k}: {v}" for k, v in row.items()))

        return [{
            "content": "\n".join(rows),
            "metadata": {
                "source": str(path),
                "title": path.stem,
                "page": None,
            }
        }]
