from uuid import UUID
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.generation.llm import LLMProviderError
from app.ingestion.parser import SUPPORTED_EXTENSIONS
from app.repositories.evaluation_repo import EvaluationRepository
from app.schemas.api import (
    DocumentIngestResponse,
    DocumentOut,
    EvaluationComparisonOut,
    EvaluationDatasetCreate,
    EvaluationDatasetOut,
    EvaluationRunOut,
    EvaluationRunRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.evaluation_service import EvaluationService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    db_status = "ok"
    pgvector_status = "ok"
    try:
        db.execute(text("SELECT 1"))
        ext = db.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")).scalar()
        if ext != "vector":
            pgvector_status = "missing"
    except Exception:
        db_status = "error"
        pgvector_status = "unknown"

    overall = "healthy" if db_status == "ok" and pgvector_status == "ok" else "degraded"
    return HealthResponse(
        status=overall,
        database=db_status,
        pgvector=pgvector_status,
        environment=settings.app_env,
    )


@router.post("/documents/ingest", response_model=DocumentIngestResponse, tags=["Documents"])
async def ingest_document(
    file: UploadFile = File(...),
    chunk_size: int | None = Query(default=None, ge=100, le=4000),
    chunk_overlap: int | None = Query(default=None, ge=0, le=1000),
    db: Session = Depends(get_db),
) -> DocumentIngestResponse:
    filename = file.filename or "unnamed.txt"
    if not any(filename.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    service = IngestionService(db)
    try:
        return service.ingest_file(
            filename=filename,
            content_type=file.content_type or "application/octet-stream",
            raw_bytes=raw_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/documents", response_model=list[DocumentOut], tags=["Documents"])
def list_documents(db: Session = Depends(get_db)) -> list[DocumentOut]:
    return IngestionService(db).list_documents()


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Documents"])
def delete_document(doc_id: UUID, db: Session = Depends(get_db)) -> None:
    deleted = IngestionService(db).delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")


@router.post("/rag/query", response_model=QueryResponse, tags=["RAG"])
def query_rag(req: QueryRequest, db: Session = Depends(get_db)) -> QueryResponse:
    service = RAGService(db)
    try:
        return service.query(req.question, top_k=req.top_k, use_reranker=req.use_reranker)
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/evaluation/seed", response_model=EvaluationDatasetOut, tags=["Evaluation"])
def seed_evaluation_dataset(db: Session = Depends(get_db)) -> EvaluationDatasetOut:
    dataset = EvaluationService(db).seed_default_dataset()
    questions = EvaluationRepository(db).get_questions(dataset.id)
    return EvaluationDatasetOut(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        question_count=len(questions),
        created_at=dataset.created_at,
    )


@router.post("/evaluation/datasets", response_model=EvaluationDatasetOut, tags=["Evaluation"])
def create_evaluation_dataset(
    payload: EvaluationDatasetCreate,
    db: Session = Depends(get_db),
) -> EvaluationDatasetOut:
    repo = EvaluationRepository(db)
    if repo.get_dataset_by_name(payload.name):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Dataset name already exists.")
    dataset = repo.create_dataset(
        name=payload.name,
        description=payload.description,
        questions=[q.model_dump() for q in payload.questions],
    )
    return EvaluationDatasetOut(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        question_count=len(payload.questions),
        created_at=dataset.created_at,
    )


@router.get("/evaluation/datasets", response_model=list[EvaluationDatasetOut], tags=["Evaluation"])
def list_evaluation_datasets(db: Session = Depends(get_db)) -> list[EvaluationDatasetOut]:
    rows = EvaluationRepository(db).list_datasets()
    return [
        EvaluationDatasetOut(
            id=ds.id,
            name=ds.name,
            description=ds.description,
            question_count=q_count,
            created_at=ds.created_at,
        )
        for ds, q_count in rows
    ]


@router.post("/evaluation/run", response_model=EvaluationRunOut, tags=["Evaluation"])
def run_evaluation(req: EvaluationRunRequest, db: Session = Depends(get_db)) -> EvaluationRunOut:
    service = EvaluationService(db)
    try:
        run = service.run_evaluation(req)
        return EvaluationRunOut.model_validate(run)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/evaluation/runs", response_model=list[EvaluationRunOut], tags=["Evaluation"])
def list_evaluation_runs(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[EvaluationRunOut]:
    runs = EvaluationRepository(db).list_runs(limit=limit)
    return [EvaluationRunOut.model_validate(r) for r in runs]


@router.get("/evaluation/runs/{run_id}/compare", response_model=EvaluationComparisonOut, tags=["Evaluation"])
def compare_evaluation_run(run_id: UUID, db: Session = Depends(get_db)) -> EvaluationComparisonOut:
    try:
        return EvaluationService(db).compare_with_baseline(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
