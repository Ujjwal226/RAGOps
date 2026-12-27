"""Safe in-place re-embedding CLI for migrating existing chunks to Jina embeddings."""

import argparse
import sys

from sqlalchemy import select

from app.core.logging import get_logger, setup_logging
from app.db.models import DocumentChunk
from app.db.session import SessionLocal
from app.embeddings.provider import get_embedding_provider

logger = get_logger(__name__)


def reembed_all_chunks(batch_size: int = 64, dry_run: bool = False) -> int:
    db = SessionLocal()
    updated = 0
    try:
        chunks = list(db.scalars(select(DocumentChunk).order_by(DocumentChunk.created_at.asc())).all())
        logger.info("Found %d existing document chunks.", len(chunks))
        if dry_run or not chunks:
            return len(chunks) if dry_run else 0

        provider = get_embedding_provider()
        logger.info("Re-embedding %d chunks using %s...", len(chunks), provider.model_name)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            embeddings = provider.embed_texts([c.content for c in batch])
            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb
                updated += 1
            db.commit()
            logger.info("Re-embedded %d / %d chunks", updated, len(chunks))
        return updated
    finally:
        db.close()


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Re-embed all existing DocumentChunk rows in-place.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for re-embedding")
    parser.add_argument("--dry-run", action="store_true", help="Count existing chunks without modifying them")
    args = parser.parse_args()
    reembed_all_chunks(batch_size=args.batch_size, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
