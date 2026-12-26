from datetime import datetime
from typing import Any
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: str
    environment: str


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    content_type: str
    content_hash: str
    char_count: int
    chunk_count: int = 0
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class DocumentIngestResponse(BaseModel):
    document: DocumentOut
    duplicate: bool = False
    message: str


class RetrievedChunkOut(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float
    rerank_score: float | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_reranker: bool | None = None


class CitationOut(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    retrieved_chunks: list[RetrievedChunkOut]
    model: str


class EvaluationQuestionIn(BaseModel):
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    relevant_doc_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class EvaluationDatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    questions: list[EvaluationQuestionIn] = Field(default_factory=list)


class EvaluationDatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str
    question_count: int = 0
    created_at: datetime


class EvaluationRunRequest(BaseModel):
    dataset_id: UUID
    experiment_name: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    is_baseline: bool = False
    run_llm_eval: bool = False
    min_recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)


class EvaluationRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    dataset_id: UUID
    experiment_id: UUID | None = None
    is_baseline: bool
    status: str
    top_k: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit_rate: float
    answer_relevance: float | None = None
    faithfulness: float | None = None
    passed_gate: bool
    config_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EvaluationComparisonOut(BaseModel):
    current_run: EvaluationRunOut
    baseline_run: EvaluationRunOut | None = None
    recall_delta: float | None = None
    precision_delta: float | None = None
    mrr_delta: float | None = None
    hit_rate_delta: float | None = None
    regression_detected: bool = False
    reasons: list[str] = Field(default_factory=list)
