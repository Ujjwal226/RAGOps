from uuid import uuid4
import pytest
from app.generation.llm import GroqLLMProvider, LLMProviderError, build_citations, build_rag_prompt
from app.retrieval.hybrid import RetrievedChunk


def test_groq_provider_missing_key_raises():
    with pytest.raises(LLMProviderError):
        GroqLLMProvider(api_key="", model="llama-3.1-8b-instant")
    with pytest.raises(LLMProviderError):
        GroqLLMProvider(api_key="your_groq_api_key_here", model="llama-3.1-8b-instant")


def test_build_rag_prompt_and_citations():
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="arch.md",
        chunk_index=0,
        content="RAGOps uses FastAPI and PostgreSQL 18.",
        vector_score=0.91,
        keyword_score=0.55,
        rrf_score=0.032,
        rerank_score=0.88,
        metadata_json={},
    )
    sys_prompt, user_prompt = build_rag_prompt("What does RAGOps use?", [chunk])
    assert "[Source 1]" in user_prompt
    assert "arch.md" in user_prompt
    assert "ONLY the provided context" in sys_prompt

    citations = build_citations([chunk])
    assert len(citations) == 1
    assert citations[0].chunk_id == chunk.chunk_id
    assert citations[0].score == 0.88
