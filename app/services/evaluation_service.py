from uuid import UUID
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import EvaluationDataset, EvaluationResult, EvaluationRun
from app.evaluation.dataset import SAMPLE_DOCUMENTS, SEED_QUESTIONS
from app.evaluation.metrics import (
    compute_retrieval_metrics,
    compute_token_overlap_faithfulness,
    compute_token_overlap_relevance,
)
from app.repositories.evaluation_repo import EvaluationRepository
from app.retrieval.hybrid import HybridRetriever
from app.schemas.api import (
    EvaluationComparisonOut,
    EvaluationRunOut,
    EvaluationRunRequest,
)
from app.services.ingestion_service import IngestionService

logger = get_logger(__name__)


class EvaluationService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = EvaluationRepository(db)
        self.settings = get_settings()

    def seed_default_dataset(self) -> EvaluationDataset:
        existing = self.repo.get_dataset_by_name("ragops-default-eval")
        if existing:
            return existing

        ingestion = IngestionService(self.db)
        filename_to_doc_id: dict[str, str] = {}

        for doc_spec in SAMPLE_DOCUMENTS:
            res = ingestion.ingest_file(
                filename=doc_spec["filename"],
                content_type="text/markdown" if doc_spec["filename"].endswith(".md") else "text/plain",
                raw_bytes=doc_spec["content"].encode("utf-8"),
                metadata={"source": "seed"},
            )
            filename_to_doc_id[doc_spec["filename"]] = str(res.document.id)

        questions_payload = []
        for q in SEED_QUESTIONS:
            doc_id = filename_to_doc_id.get(q["source_filename"])
            questions_payload.append(
                {
                    "question": q["question"],
                    "expected_answer": q["expected_answer"],
                    "relevant_doc_ids": [doc_id] if doc_id else [],
                    "relevant_chunk_ids": [],
                    "metadata_json": {"source_filename": q["source_filename"]},
                }
            )

        dataset = self.repo.create_dataset(
            name="ragops-default-eval",
            description="Default 18-question RAGOps evaluation dataset",
            questions=questions_payload,
        )
        logger.info("Seeded default evaluation dataset '%s' with %d questions", dataset.name, len(questions_payload))
        return dataset

    def run_evaluation(self, req: EvaluationRunRequest) -> EvaluationRun:
        dataset = self.repo.get_dataset(req.dataset_id)
        if not dataset:
            raise ValueError(f"Evaluation dataset {req.dataset_id} not found.")

        questions = self.repo.get_questions(req.dataset_id)
        if not questions:
            raise ValueError(f"Evaluation dataset {req.dataset_id} has no questions.")

        experiment_id: UUID | None = None
        if req.experiment_name:
            exp = self.repo.get_or_create_experiment(
                name=req.experiment_name,
                config_json={"top_k": req.top_k, "rrf_k": self.settings.rrf_k},
            )
            experiment_id = exp.id

        retriever = HybridRetriever(self.db)
        min_recall = req.min_recall_at_k if req.min_recall_at_k is not None else self.settings.min_recall_at_k

        total_recall = 0.0
        total_precision = 0.0
        total_mrr = 0.0
        total_hits = 0
        total_rel = 0.0
        total_faith = 0.0
        results_to_save: list[EvaluationResult] = []

        run = self.repo.create_run(
            dataset_id=dataset.id,
            experiment_id=experiment_id,
            is_baseline=req.is_baseline,
            status="running",
            top_k=req.top_k,
            config_json={
                "min_recall_at_k": min_recall,
                "rrf_k": self.settings.rrf_k,
                "embedding_model": self.settings.embedding_model,
                "reranker_enabled": self.settings.enable_reranker,
            },
        )

        for q in questions:
            chunks = retriever.retrieve(q.question, top_k=req.top_k)
            retrieved_chunk_ids = [str(c.chunk_id) for c in chunks]
            retrieved_doc_ids = [str(c.document_id) for c in chunks]

            # Use chunk_ids if specified, otherwise evaluate at document_id level
            if q.relevant_chunk_ids:
                metrics = compute_retrieval_metrics(retrieved_chunk_ids, q.relevant_chunk_ids, req.top_k)
            else:
                # Deduplicate retrieved_doc_ids preserving order for doc-level Recall/Precision
                seen_docs: list[str] = []
                for did in retrieved_doc_ids:
                    if did not in seen_docs:
                        seen_docs.append(did)
                metrics = compute_retrieval_metrics(seen_docs, q.relevant_doc_ids, req.top_k)

            contexts = [c.content for c in chunks]
            # Deterministic lexical relevance/faithfulness against expected answer & retrieved contexts
            rel_score = compute_token_overlap_relevance(q.question, q.expected_answer)
            faith_score = compute_token_overlap_faithfulness(q.expected_answer, contexts)

            total_recall += metrics.recall_at_k
            total_precision += metrics.precision_at_k
            total_mrr += metrics.mrr
            total_hits += 1 if metrics.hit else 0
            total_rel += rel_score
            total_faith += faith_score

            results_to_save.append(
                EvaluationResult(
                    run_id=run.id,
                    question_id=q.id,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    retrieved_doc_ids=retrieved_doc_ids,
                    generated_answer=None,
                    recall_at_k=metrics.recall_at_k,
                    precision_at_k=metrics.precision_at_k,
                    mrr=metrics.mrr,
                    hit=metrics.hit,
                    answer_relevance=rel_score,
                    faithfulness=faith_score,
                )
            )

        n = len(questions)
        avg_recall = total_recall / n
        avg_precision = total_precision / n
        avg_mrr = total_mrr / n
        hit_rate = total_hits / n
        avg_rel = total_rel / n
        avg_faith = total_faith / n

        passed_gate = avg_recall >= min_recall

        run.status = "completed"
        run.recall_at_k = avg_recall
        run.precision_at_k = avg_precision
        run.mrr = avg_mrr
        run.hit_rate = hit_rate
        run.answer_relevance = avg_rel
        run.faithfulness = avg_faith
        run.passed_gate = passed_gate

        self.db.commit()
        self.db.refresh(run)
        self.repo.add_results(results_to_save)

        logger.info(
            "Evaluation run %s completed: Recall@%d=%.3f, Precision@%d=%.3f, MRR=%.3f, HitRate=%.3f, Passed=%s",
            run.id,
            req.top_k,
            avg_recall,
            req.top_k,
            avg_precision,
            avg_mrr,
            hit_rate,
            passed_gate,
        )
        return run

    def compare_with_baseline(self, run_id: UUID, max_regression_drop: float = 0.05) -> EvaluationComparisonOut:
        current = self.repo.get_run(run_id)
        if not current:
            raise ValueError(f"Evaluation run {run_id} not found.")

        baseline = self.repo.get_latest_baseline(current.dataset_id)
        min_recall = current.config_json.get("min_recall_at_k", self.settings.min_recall_at_k)

        reasons: list[str] = []
        regression_detected = False

        if current.recall_at_k < min_recall:
            regression_detected = True
            reasons.append(f"Recall@{current.top_k} ({current.recall_at_k:.3f}) is below MIN_RECALL_AT_K ({min_recall:.3f}).")

        recall_delta = None
        precision_delta = None
        mrr_delta = None
        hit_rate_delta = None

        if baseline and baseline.id != current.id:
            recall_delta = current.recall_at_k - baseline.recall_at_k
            precision_delta = current.precision_at_k - baseline.precision_at_k
            mrr_delta = current.mrr - baseline.mrr
            hit_rate_delta = current.hit_rate - baseline.hit_rate

            if recall_delta < -max_regression_drop:
                regression_detected = True
                reasons.append(
                    f"Recall@{current.top_k} regressed by {abs(recall_delta):.3f} compared to baseline ({baseline.recall_at_k:.3f})."
                )

        return EvaluationComparisonOut(
            current_run=EvaluationRunOut.model_validate(current),
            baseline_run=EvaluationRunOut.model_validate(baseline) if baseline else None,
            recall_delta=recall_delta,
            precision_delta=precision_delta,
            mrr_delta=mrr_delta,
            hit_rate_delta=hit_rate_delta,
            regression_detected=regression_detected,
            reasons=reasons,
        )
