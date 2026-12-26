from dataclasses import dataclass


@dataclass
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit: bool


def compute_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> RetrievalMetrics:
    """Compute deterministic retrieval metrics for a single query.

    Uses chunk IDs when provided, or document IDs as fallback.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    top_k_ids = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    if not relevant_set:
        return RetrievalMetrics(recall_at_k=0.0, precision_at_k=0.0, mrr=0.0, hit=False)

    hits_in_k = [1 for rid in top_k_ids if rid in relevant_set]
    num_hits = len(hits_in_k)

    recall = num_hits / len(relevant_set)
    precision = num_hits / k
    hit = num_hits > 0

    mrr = 0.0
    for rank, rid in enumerate(top_k_ids, start=1):
        if rid in relevant_set:
            mrr = 1.0 / rank
            break

    return RetrievalMetrics(
        recall_at_k=float(recall),
        precision_at_k=float(precision),
        mrr=float(mrr),
        hit=hit,
    )


def compute_token_overlap_faithfulness(answer: str, contexts: list[str]) -> float:
    """Deterministic lexical faithfulness fallback when LLM-based RAGAS is disabled."""
    if not answer.strip() or not contexts:
        return 0.0
    answer_tokens = {t.lower().strip(".,;:!?()[]{}\"'") for t in answer.split() if len(t) > 3}
    if not answer_tokens:
        return 0.0
    context_tokens = set()
    for ctx in contexts:
        context_tokens.update(t.lower().strip(".,;:!?()[]{}\"'") for t in ctx.split() if len(t) > 3)
    overlap = len(answer_tokens & context_tokens)
    return min(1.0, overlap / len(answer_tokens))


def compute_token_overlap_relevance(question: str, answer: str) -> float:
    """Deterministic lexical answer relevance fallback."""
    if not question.strip() or not answer.strip():
        return 0.0
    q_tokens = {t.lower().strip(".,;:!?()[]{}\"'") for t in question.split() if len(t) > 3}
    a_tokens = {t.lower().strip(".,;:!?()[]{}\"'") for t in answer.split() if len(t) > 3}
    if not q_tokens:
        return 0.0
    return min(1.0, len(q_tokens & a_tokens) / len(q_tokens))
