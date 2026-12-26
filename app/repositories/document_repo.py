from uuid import UUID
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.db.models import Document, DocumentChunk


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, doc_id: UUID) -> Document | None:
        return self.db.get(Document, doc_id)

    def get_by_hash(self, content_hash: str) -> Document | None:
        stmt = select(Document).where(Document.content_hash == content_hash)
        return self.db.scalar(stmt)

    def list_documents(self) -> list[tuple[Document, int]]:
        stmt = (
            select(Document, func.count(DocumentChunk.id))
            .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
        )
        return list(self.db.execute(stmt).all())

    def create_document_with_chunks(
        self,
        filename: str,
        content_type: str,
        content_hash: str,
        char_count: int,
        metadata_json: dict,
        chunks_data: list[dict],
    ) -> Document:
        doc = Document(
            filename=filename,
            content_type=content_type,
            content_hash=content_hash,
            char_count=char_count,
            metadata_json=metadata_json,
        )
        self.db.add(doc)
        self.db.flush()

        for c in chunks_data:
            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=c["chunk_index"],
                content=c["content"],
                token_count=c["token_count"],
                embedding=c["embedding"],
                metadata_json=c.get("metadata_json", {}),
            )
            self.db.add(chunk)

        self.db.commit()
        self.db.refresh(doc)
        return doc

    def delete_document(self, doc_id: UUID) -> bool:
        doc = self.get_by_id(doc_id)
        if not doc:
            return False
        self.db.delete(doc)
        self.db.commit()
        return True
