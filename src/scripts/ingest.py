"""
Document ingestion script for indexing documents into the vector store.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import load_settings
from app.core.logging import setup_logging, get_logger
from app.bootstrap import build_container

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Index documents into the knowledge base")
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to file or directory to index",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="demo",
        help="User ID for document ownership",
    )
    parser.add_argument(
        "--tenant-id",
        type=str,
        default=None,
        help="Tenant ID for multi-tenant isolation",
    )
    parser.add_argument(
        "--visibility",
        type=str,
        choices=["private", "tenant", "public"],
        default="private",
        help="Document visibility level",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="Recursively index subdirectories",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_false",
        dest="recursive",
        help="Don't recursively index subdirectories",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=None,
        help="File extensions to index (default: all supported)",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Force reindex even if unchanged",
    )

    args = parser.parse_args()

    # Setup logging
    settings = load_settings()
    setup_logging(settings.log_level)

    logger.info(f"Starting ingestion: path={args.path}, user={args.user_id}")

    # Build container
    try:
        container = build_container(settings)
    except Exception as e:
        logger.error(f"Failed to build container: {e}")
        sys.exit(1)

    # Index documents
    path = Path(args.path)

    if not path.exists():
        logger.error(f"Path does not exist: {args.path}")
        sys.exit(1)

    if path.is_file():
        # Index single file
        result = container.document_index_service.index_file(
            file_path=str(path),
            user_id=args.user_id,
            tenant_id=args.tenant_id,
            visibility=args.visibility,
        )

        if result.skipped:
            logger.info(f"Skipped: {result.reason}")
        else:
            logger.info(f"Indexed: {result.chunks_indexed} chunks")

        print(f"Document: {path.name}")
        print(f"Status: {'Skipped' if result.skipped else 'Indexed'}")
        print(f"Chunks: {result.chunks_indexed}")
        if result.reason:
            print(f"Reason: {result.reason}")

    elif path.is_dir():
        # Index directory
        results = container.document_index_service.index_directory(
            directory=str(path),
            user_id=args.user_id,
            tenant_id=args.tenant_id,
            visibility=args.visibility,
            recursive=args.recursive,
            extensions=args.extensions,
        )

        indexed = sum(1 for r in results if not r.skipped)
        skipped = sum(1 for r in results if r.skipped)
        total_chunks = sum(r.chunks_indexed for r in results)

        print(f"\nIndexed: {indexed}")
        print(f"Skipped: {skipped}")
        print(f"Chunks: {total_chunks}")

        # Show failures
        failures = [r for r in results if r.reason and "error" in r.reason.lower()]
        if failures:
            print("\nFailures:")
            for r in failures:
                print(f"  - {r.reason}")

    logger.info("Ingestion complete")


if __name__ == "__main__":
    main()
