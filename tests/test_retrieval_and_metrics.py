from uuid import uuid4
from app.evaluation.metrics import (
    compute_retrieval_metrics,
    compute_token_overlap_faithfulness,
    compute_token_overlap_relevance,
)
from app.retrieval.hybrid import reciprocal_rank_fusion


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
