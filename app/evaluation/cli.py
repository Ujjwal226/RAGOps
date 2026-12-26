import argparse
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.db.session import SessionLocal
from app.schemas.api import EvaluationRunRequest
from app.services.evaluation_service import EvaluationService

logger = get_logger(__name__)


def main() -> int:
    setup_logging()
    settings = get_settings()

    parser = argparse.ArgumentParser(description="RAGOps CI/CD Evaluation & Regression Gate CLI")
    parser.add_argument("--top-k", type=int, default=settings.eval_top_k, help="Top-K retrieval depth")
    parser.add_argument(
        "--min-recall",
        type=float,
        default=settings.min_recall_at_k,
        help="Minimum required Recall@K threshold",
    )
    parser.add_argument("--baseline", action="store_true", help="Mark this run as a baseline")
    parser.add_argument("--experiment", type=str, default="ci-gate", help="Experiment name")
    parser.add_argument("--output", type=str, default="eval_report.json", help="JSON report output path")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        service = EvaluationService(db)
        dataset = service.seed_default_dataset()

        run = service.run_evaluation(
            EvaluationRunRequest(
                dataset_id=dataset.id,
                experiment_name=args.experiment,
                top_k=args.top_k,
                is_baseline=args.baseline,
                min_recall_at_k=args.min_recall,
            )
        )
        comparison = service.compare_with_baseline(run.id)

        report = {
            "run_id": str(run.id),
            "dataset_id": str(dataset.id),
            "dataset_name": dataset.name,
            "top_k": run.top_k,
            "min_recall_at_k": args.min_recall,
            "metrics": {
                "recall_at_k": round(run.recall_at_k, 4),
                "precision_at_k": round(run.precision_at_k, 4),
                "mrr": round(run.mrr, 4),
                "hit_rate": round(run.hit_rate, 4),
                "answer_relevance": round(run.answer_relevance or 0.0, 4),
                "faithfulness": round(run.faithfulness or 0.0, 4),
            },
            "passed_gate": not comparison.regression_detected,
            "regression_detected": comparison.regression_detected,
            "reasons": comparison.reasons,
        }

        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))

        if comparison.regression_detected:
            logger.error("Quality gate FAILED: %s", "; ".join(comparison.reasons))
            return 1

        logger.info("Quality gate PASSED.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
