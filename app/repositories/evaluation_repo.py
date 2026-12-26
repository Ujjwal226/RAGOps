from uuid import UUID
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.db.models import (
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationResult,
    EvaluationRun,
    Experiment,
)


class EvaluationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_dataset(self, dataset_id: UUID) -> EvaluationDataset | None:
        return self.db.get(EvaluationDataset, dataset_id)

    def get_dataset_by_name(self, name: str) -> EvaluationDataset | None:
        return self.db.scalar(select(EvaluationDataset).where(EvaluationDataset.name == name))

    def list_datasets(self) -> list[tuple[EvaluationDataset, int]]:
        stmt = (
            select(EvaluationDataset, func.count(EvaluationQuestion.id))
            .outerjoin(EvaluationQuestion, EvaluationDataset.id == EvaluationQuestion.dataset_id)
            .group_by(EvaluationDataset.id)
            .order_by(EvaluationDataset.created_at.desc())
        )
        return list(self.db.execute(stmt).all())

    def create_dataset(self, name: str, description: str, questions: list[dict]) -> EvaluationDataset:
        dataset = EvaluationDataset(name=name, description=description)
        self.db.add(dataset)
        self.db.flush()

        for q in questions:
            self.db.add(
                EvaluationQuestion(
                    dataset_id=dataset.id,
                    question=q["question"],
                    expected_answer=q["expected_answer"],
                    relevant_doc_ids=q.get("relevant_doc_ids", []),
                    relevant_chunk_ids=q.get("relevant_chunk_ids", []),
                    metadata_json=q.get("metadata_json", {}),
                )
            )
        self.db.commit()
        self.db.refresh(dataset)
        return dataset

    def get_questions(self, dataset_id: UUID) -> list[EvaluationQuestion]:
        stmt = select(EvaluationQuestion).where(EvaluationQuestion.dataset_id == dataset_id)
        return list(self.db.scalars(stmt).all())

    def get_or_create_experiment(self, name: str, config_json: dict | None = None) -> Experiment:
        exp = self.db.scalar(select(Experiment).where(Experiment.name == name))
        if exp:
            return exp
        exp = Experiment(name=name, config_json=config_json or {})
        self.db.add(exp)
        self.db.commit()
        self.db.refresh(exp)
        return exp

    def create_run(self, **kwargs) -> EvaluationRun:
        run = EvaluationRun(**kwargs)
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def add_results(self, results: list[EvaluationResult]) -> None:
        self.db.add_all(results)
        self.db.commit()

    def get_run(self, run_id: UUID) -> EvaluationRun | None:
        return self.db.get(EvaluationRun, run_id)

    def list_runs(self, limit: int = 50) -> list[EvaluationRun]:
        stmt = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)
        return list(self.db.scalars(stmt).all())

    def get_latest_baseline(self, dataset_id: UUID) -> EvaluationRun | None:
        stmt = (
            select(EvaluationRun)
            .where(EvaluationRun.dataset_id == dataset_id, EvaluationRun.is_baseline.is_(True))
            .order_by(EvaluationRun.created_at.desc())
            .limit(1)
        )
        return self.db.scalar(stmt)
