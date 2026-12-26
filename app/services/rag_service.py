from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.generation.llm import (
    LLMProviderError,
    build_citations,
    build_rag_prompt,
    get_llm_provider,
)
from app.retrieval.hybrid import HybridRetriever
from app.schemas.api import QueryResponse, RetrievedChunkOut

logger = get_logger(__name__)


class RAGService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()
        self.retriever = HybridRetriever(db)

    def query(
        self,
        question: str,
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> QueryResponse:
        chunks = self.retriever.retrieve(question, top_k=top_k, use_reranker=use_reranker)
        retrieved_out = [
            RetrievedChunkOut(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                content=c.content,
                vector_score=c.vector_score,
                keyword_score=c.keyword_score,
                rrf_score=c.rrf_score,
                rerank_score=c.rerank_score,
                metadata_json=c.metadata_json,
            )
            for c in chunks
        ]

        if not chunks:
            return QueryResponse(
                question=question,
                answer="No relevant documents were found in the knowledge base to answer this question.",
                citations=[],
                retrieved_chunks=[],
                model=self.settings.groq_model,
            )

        citations = build_citations(chunks)
        system_prompt, user_prompt = build_rag_prompt(question, chunks)

        try:
            llm = get_llm_provider()
            answer = llm.generate(system_prompt, user_prompt)
        except LLMProviderError as exc:
            logger.warning("LLM generation failed: %s", exc)
            raise

        return QueryResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_out,
            model=self.settings.groq_model,
        )
