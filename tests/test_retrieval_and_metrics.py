from uuid import uuid4
from unittest.mock import MagicMock, patch
from app.embeddings.provider import EmbeddingProvider
from app.evaluation.metrics import (
    compute_retrieval_metrics,
    compute_token_overlap_faithfulness,
    compute_token_overlap_relevance,
)
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_merges_and_ranks():
    id_a = uuid4()
    id_b = uuid4()
    id_c = uuid4()

    vec = [
        {"chunk_id": id_a, "document_id": uuid4(), "filename": "a.md", "chunk_index": 0, "content": "A", "metadata_json": {}, "score": 0.9},
        {"chunk_id": id_b, "document_id": uuid4(), "filename": "b.md", "chunk_index": 0, "content": "B", "metadata_json": {}, "score": 0.8},
    ]
    kw = [
        {"chunk_id": id_b, "document_id": uuid4(), "filename": "b.md", "chunk_index": 0, "content": "B", "metadata_json": {}, "score": 0.7},
        {"chunk_id": id_c, "document_id": uuid4(), "filename": "c.md", "chunk_index": 0, "content": "C", "metadata_json": {}, "score": 0.6},
    ]

    fused = reciprocal_rank_fusion(vec, kw, rrf_k=60)
    # id_b appears in both lists so it should rank first
    assert fused[0]["chunk_id"] == id_b
    assert fused[0]["vector_score"] == 0.8
    assert fused[0]["keyword_score"] == 0.7


def test_compute_retrieval_metrics_perfect_and_miss():
    m1 = compute_retrieval_metrics(["d1", "d2", "d3"], ["d1"], k=3)
    assert m1.recall_at_k == 1.0
    assert m1.mrr == 1.0
    assert m1.hit is True

    m2 = compute_retrieval_metrics(["d2", "d3", "d1"], ["d1"], k=3)
    assert m2.recall_at_k == 1.0
    assert abs(m2.mrr - (1.0 / 3.0)) < 1e-6

    m3 = compute_retrieval_metrics(["d2", "d3"], ["d1"], k=2)
    assert m3.recall_at_k == 0.0
    assert m3.mrr == 0.0
    assert m3.hit is False


def test_deterministic_faithfulness_and_relevance():
    faith = compute_token_overlap_faithfulness(
        "RAGOps uses PostgreSQL with pgvector.",
        ["RAGOps stores embeddings in PostgreSQL using pgvector."],
    )
    assert faith > 0.5

    rel = compute_token_overlap_relevance(
        "What database does RAGOps use?",
        "RAGOps uses PostgreSQL database.",
    )
    assert rel >= 0.4


def test_embedding_provider_lazy_loading():
    with patch("sentence_transformers.SentenceTransformer") as mock_st:
        provider = EmbeddingProvider("sentence-transformers/all-MiniLM-L6-v2")
        mock_st.assert_not_called()
        assert provider._model is None


def test_hybrid_retriever_skips_reranker_when_disabled():
    mock_db = MagicMock()
    retriever = HybridRetriever(mock_db)
    with patch.object(retriever, "_vector_search", return_value=[
        {"chunk_id": uuid4(), "document_id": uuid4(), "filename": "a.md", "chunk_index": 0, "content": "A", "metadata_json": {}, "score": 0.9},
        {"chunk_id": uuid4(), "document_id": uuid4(), "filename": "b.md", "chunk_index": 0, "content": "B", "metadata_json": {}, "score": 0.8},
    ]), patch.object(retriever, "_keyword_search", return_value=[]), \
         patch("app.retrieval.hybrid.get_embedding_provider") as mock_embed, \
         patch("app.retrieval.hybrid.get_reranker") as mock_reranker:
        mock_embed.return_value.embed_query.return_value = [0.1] * 384
        results = retriever.retrieve("test query", top_k=2, use_reranker=False)
        assert len(results) == 2
        mock_reranker.assert_not_called()


def test_explicit_reranking_works_with_mocked_reranker():
    mock_db = MagicMock()
    retriever = HybridRetriever(mock_db)
    c1, c2 = uuid4(), uuid4()
    with patch.object(retriever, "_vector_search", return_value=[
        {"chunk_id": c1, "document_id": uuid4(), "filename": "a.md", "chunk_index": 0, "content": "A", "metadata_json": {}, "score": 0.9},
        {"chunk_id": c2, "document_id": uuid4(), "filename": "b.md", "chunk_index": 0, "content": "B", "metadata_json": {}, "score": 0.8},
    ]), patch.object(retriever, "_keyword_search", return_value=[]), \
         patch("app.retrieval.hybrid.get_embedding_provider") as mock_embed, \
         patch("app.retrieval.hybrid.get_reranker") as mock_reranker:
        mock_embed.return_value.embed_query.return_value = [0.1] * 384
        mock_reranker.return_value.predict.return_value = [0.1, 0.95]
        results = retriever.retrieve("test query", top_k=2, use_reranker=True)
        mock_reranker.assert_called_once()
        assert results[0].chunk_id == c2
        assert results[0].rerank_score == 0.95
