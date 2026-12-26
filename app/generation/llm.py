from abc import ABC, abstractmethod
from groq import APITimeoutError, Groq, GroqError

from app.core.config import get_settings
from app.core.logging import get_logger
from app.retrieval.hybrid import RetrievedChunk
from app.schemas.api import CitationOut

logger = get_logger(__name__)


class LLMProviderError(Exception):
    pass


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class GroqLLMProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, timeout_seconds: int = 30) -> None:
        if not api_key or api_key == "your_groq_api_key_here":
            raise LLMProviderError("GROQ_API_KEY is not configured.")
        self.model = model
        self.client = Groq(api_key=api_key, timeout=timeout_seconds)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            content = response.choices[0].message.content
            return (content or "").strip()
        except APITimeoutError as exc:
            logger.error("Groq API request timed out: %s", exc)
            raise LLMProviderError("LLM provider timed out.") from exc
        except GroqError as exc:
            logger.error("Groq API error: %s", exc)
            raise LLMProviderError(f"LLM provider error: {exc}") from exc
        except Exception as exc:
            logger.error("Unexpected LLM error: %s", exc)
            raise LLMProviderError(f"Unexpected LLM error: {exc}") from exc


def get_llm_provider() -> LLMProvider:
    settings = get_settings()
    return GroqLLMProvider(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        timeout_seconds=settings.groq_timeout_seconds,
    )


def build_rag_prompt(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    system_prompt = (
        "You are a precise technical assistant. Answer the user's question using ONLY the provided context. "
        "Cite your sources inline using [Source N] notation corresponding to the context blocks. "
        "If the context does not contain enough information to answer the question, state clearly that "
        "the provided documents do not contain sufficient information. Never fabricate facts or citations."
    )
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Source {idx}] (file: {chunk.filename}, chunk: {chunk.chunk_index})\n{chunk.content}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"
    return system_prompt, user_prompt


def build_citations(chunks: list[RetrievedChunk]) -> list[CitationOut]:
    citations: list[CitationOut] = []
    for chunk in chunks:
        score = chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score
        citations.append(
            CitationOut(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=float(score),
                excerpt=chunk.content[:240] + ("..." if len(chunk.content) > 240 else ""),
            )
        )
    return citations
