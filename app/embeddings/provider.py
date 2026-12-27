from functools import lru_cache
from typing import TYPE_CHECKING

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"


class EmbeddingProviderError(Exception):
    pass


class EmbeddingProvider:
    """Local SentenceTransformer embedding provider (development only)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: "SentenceTransformer | None" = None

    def _get_model(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class JinaEmbeddingProvider:
    """External Jina AI REST Embeddings API provider."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "jina-embeddings-v3",
        dimension: int = 384,
        timeout_seconds: int = 30,
        batch_size: int = 64,
        endpoint: str = JINA_EMBEDDINGS_URL,
    ) -> None:
        if not api_key or api_key == "your_jina_api_key_here":
            raise EmbeddingProviderError("JINA_API_KEY is not configured.")
        self._api_key = api_key
        self.model_name = model_name
        self.dimension = dimension
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)
        self.endpoint = endpoint

    def _embed_batch(self, batch: list[str], task: str = "retrieval.passage") -> list[list[float]]:
        payload = {
            "model": self.model_name,
            "task": task,
            "dimensions": self.dimension,
            "normalized": True,
            "input": batch,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self.endpoint, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
        except httpx.TimeoutException as exc:
            logger.error("Jina Embeddings API request timed out.")
            raise EmbeddingProviderError("Jina Embeddings API request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            logger.error("Jina Embeddings API returned HTTP %s.", status_code)
            raise EmbeddingProviderError(f"Jina Embeddings API error (HTTP {status_code}).") from exc
        except Exception as exc:
            logger.error("Unexpected Jina Embeddings API error: %s", type(exc).__name__)
            raise EmbeddingProviderError(f"Jina Embeddings API error: {type(exc).__name__}") from exc

        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(batch):
            raise EmbeddingProviderError(
                f"Expected {len(batch)} embeddings from Jina API, got {len(data) if isinstance(data, list) else 'invalid'}."
            )

        sorted_items = sorted(data, key=lambda item: item.get("index", 0))
        embeddings: list[list[float]] = []
        for item in sorted_items:
            vec = item.get("embedding")
            if not isinstance(vec, list) or len(vec) != self.dimension:
                got_dim = len(vec) if isinstance(vec, list) else "invalid"
                raise EmbeddingProviderError(
                    f"Expected {self.dimension}-dim embedding from Jina API, got {got_dim}."
                )
            embeddings.append([float(x) for x in vec])
        return embeddings

    def embed_texts(self, texts: list[str], task: str = "retrieval.passage") -> list[list[float]]:
        if not texts:
            return []
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            all_embeddings.extend(self._embed_batch(batch, task=task))
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query], task="retrieval.query")[0]


@lru_cache
def get_embedding_provider() -> EmbeddingProvider | JinaEmbeddingProvider:
    settings = get_settings()
    if settings.embedding_provider.lower() == "jina":
        return JinaEmbeddingProvider(
            api_key=settings.jina_api_key,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            timeout_seconds=settings.jina_timeout_seconds,
            batch_size=settings.jina_batch_size,
        )
    return EmbeddingProvider(settings.embedding_model)
