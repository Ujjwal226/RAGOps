from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.core.logging import get_logger
from app.embeddings.provider import get_embedding_provider

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    vector_score: float | None
    keyword_score: float | None
    rrf_score: float
    rerank_score: float | None
    metadata_json: dict[str, Any]


@lru_cache
def get_reranker() -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    settings = get_settings()
    logger.info("Loading Cross-Encoder reranker: %s", settings.reranker_model)
    return CrossEncoder(settings.reranker_model)


def reciprocal_rank_fusion(
    vector_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    fused: dict[UUID, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunk_id"]
        fused[cid] = {
            **item,
            "vector_score": item["score"],
            "keyword_score": None,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    for rank, item in enumerate(keyword_results, start=1):
        cid = item["chunk_id"]
        if cid in fused:
            fused[cid]["keyword_score"] = item["score"]
            fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
        else:
            fused[cid] = {
                **item,
                "vector_score": None,
                "keyword_score": item["score"],
                "rrf_score": 1.0 / (rrf_k + rank),
            }

    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)


class HybridRetriever:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedding_provider()
        return self._embedder

    def _vector_search(self, query_embedding: list[float], limit: int) -> list[dict[str, Any]]:
        embedding_str = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        sql = text(
            """
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.filename,
                dc.chunk_index,
                dc.content,
                dc.metadata_json,
                1 - (dc.embedding <=> CAST(:embedding AS vector)) AS score
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            ORDER BY dc.embedding <=> CAST(:embedding AS vector) ASC
            LIMIT :limit
            """
        )
        rows = self.db.execute(sql, {"embedding": embedding_str, "limit": limit}).mappings().all()
        return [dict(r) for r in rows]

    def _keyword_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.filename,
                dc.chunk_index,
                dc.content,
                dc.metadata_json,
                ts_rank_cd(dc.search_vector, plainto_tsquery('english', :query)) AS score
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE dc.search_vector @@ plainto_tsquery('english', :query)
            ORDER BY score DESC
            LIMIT :limit
            """
        )
        rows = self.db.execute(sql, {"query": query, "limit": limit}).mappings().all()
        return [dict(r) for r in rows]

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.rag_top_k
        candidates_k = max(self.settings.retrieval_candidates_k, k * 2)
        rerank_enabled = self.settings.enable_reranker if use_reranker is None else use_reranker

        query_embedding = self.embedder.embed_query(query)
        vec_rows = self._vector_search(query_embedding, candidates_k)
        kw_rows = self._keyword_search(query, candidates_k)

        fused = reciprocal_rank_fusion(vec_rows, kw_rows, rrf_k=self.settings.rrf_k)
        candidates = fused[:candidates_k]

        if not candidates:
            return []

        if rerank_enabled and len(candidates) > 1:
            try:
                reranker = get_reranker()
                pairs = [(query, c["content"]) for c in candidates]
                scores = reranker.predict(pairs)
                for c, s in zip(candidates, scores):
                    c["rerank_score"] = float(s)
                candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            except Exception as exc:
                logger.warning("Reranker failed, falling back to RRF order: %s", exc)
                for c in candidates:
                    c["rerank_score"] = None
        else:
            for c in candidates:
                c["rerank_score"] = None

        top_results = candidates[:k]
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                filename=r["filename"],
                chunk_index=r["chunk_index"],
                content=r["content"],
                vector_score=float(r["vector_score"]) if r["vector_score"] is not None else None,
                keyword_score=float(r["keyword_score"]) if r["keyword_score"] is not None else None,
                rrf_score=float(r["rrf_score"]),
                rerank_score=r["rerank_score"],
                metadata_json=r["metadata_json"] or {},
            )
            for r in top_results
        ]
