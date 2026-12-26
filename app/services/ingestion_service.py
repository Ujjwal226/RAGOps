from uuid import UUID
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.embeddings.provider import get_embedding_provider
from app.ingestion.chunker import recursive_chunk_text
from app.ingestion.parser import compute_content_hash, extract_text
from app.repositories.document_repo import DocumentRepository
from app.schemas.api import DocumentIngestResponse, DocumentOut

logger = get_logger(__name__)


class IngestionService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = DocumentRepository(db)
        self.settings = get_settings()

    def ingest_file(
        self,
        filename: str,
        content_type: str,
        raw_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        metadata: dict | None = None,
    ) -> DocumentIngestResponse:
        content_hash = compute_content_hash(raw_bytes)
        existing = self.repo.get_by_hash(content_hash)
        if existing:
            logger.info("Duplicate document skipped: %s (hash=%s)", filename, content_hash[:12])
            return DocumentIngestResponse(
                document=DocumentOut(
                    id=existing.id,
                    filename=existing.filename,
                    content_type=existing.content_type,
                    content_hash=existing.content_hash,
                    char_count=existing.char_count,
                    chunk_count=len(existing.chunks),
                    metadata_json=existing.metadata_json,
                    created_at=existing.created_at,
                ),
                duplicate=True,
                message="Document already ingested (duplicate content hash).",
            )

        text = extract_text(filename, raw_bytes)
        if not text:
            raise ValueError(f"No extractable text found in '{filename}'.")

        c_size = chunk_size or self.settings.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
        chunks = recursive_chunk_text(text, chunk_size=c_size, chunk_overlap=c_overlap)

        embedder = get_embedding_provider()
        embeddings = embedder.embed_texts([c.content for c in chunks])

        chunks_data = [
            {
                "chunk_index": c.chunk_index,
                "content": c.content,
                "token_count": c.token_count,
                "embedding": emb,
                "metadata_json": {"filename": filename, "chunk_index": c.chunk_index},
            }
            for c, emb in zip(chunks, embeddings)
        ]

        doc = self.repo.create_document_with_chunks(
            filename=filename,
            content_type=content_type,
            content_hash=content_hash,
            char_count=len(text),
            metadata_json=metadata or {},
            chunks_data=chunks_data,
        )
        logger.info("Ingested document '%s' with %d chunks", filename, len(chunks_data))

        return DocumentIngestResponse(
            document=DocumentOut(
                id=doc.id,
                filename=doc.filename,
                content_type=doc.content_type,
                content_hash=doc.content_hash,
                char_count=doc.char_count,
                chunk_count=len(chunks_data),
                metadata_json=doc.metadata_json,
                created_at=doc.created_at,
            ),
            duplicate=False,
            message=f"Successfully ingested {len(chunks_data)} chunks.",
        )

    def list_documents(self) -> list[DocumentOut]:
        rows = self.repo.list_documents()
        return [
            DocumentOut(
                id=doc.id,
                filename=doc.filename,
                content_type=doc.content_type,
                content_hash=doc.content_hash,
                char_count=doc.char_count,
                chunk_count=chunk_count,
                metadata_json=doc.metadata_json,
                created_at=doc.created_at,
            )
            for doc, chunk_count in rows
        ]

    def delete_document(self, doc_id: UUID) -> bool:
        return self.repo.delete_document(doc_id)
