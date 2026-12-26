# RAGOps — Production RAG Evaluation, Observability & Continuous Deployment Platform

RAGOps is an end-to-end Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **PostgreSQL 18 + pgvector**, **Sentence Transformers**, **Cross-Encoder**, **Groq**, and **Streamlit**. It provides document ingestion, hybrid retrieval (vector + full-text search with Reciprocal Rank Fusion and Cross-Encoder reranking), grounded answer generation with citations, deterministic & LLM-based evaluation, experiment tracking, and an automated CI/CD quality gate.

---

## Architecture

```
app/
├── api/            # FastAPI route handlers (/api/v1/*)
├── core/           # Pydantic settings & structured logging
├── db/             # SQLAlchemy 2.0 models, session, Alembic migrations
├── embeddings/     # Sentence Transformers embedding provider
├── evaluation/     # Deterministic metrics, 18-question seed dataset, CI/CD CLI
├── generation/     # Groq LLM provider abstraction, grounded prompts & citations
├── ingestion/      # PDF/TXT/MD parsing, cleaning, SHA-256 deduplication, recursive chunking
├── repositories/   # Database access layer
├── retrieval/      # Hybrid retrieval (pgvector + PostgreSQL FTS + RRF + Cross-Encoder)
└── services/       # Business logic orchestration
dashboard/
└── app.py          # Streamlit UI (communicates exclusively with FastAPI)
```

---

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and set your `GROQ_API_KEY`:
   ```bash
   cp .env.example .env
   ```

2. Start PostgreSQL (with `pgvector`), FastAPI backend, and Streamlit dashboard:
   ```bash
   docker compose up --build
   ```

3. Access the services:
   - **FastAPI Docs**: http://localhost:8000/docs
   - **Streamlit Dashboard**: http://localhost:8501

---

## Local Development

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start PostgreSQL 18 with `pgvector` and run migrations:
   ```bash
   alembic upgrade head
   ```
3. Run the API server:
   ```bash
   uvicorn app.main:app --reload
   ```
4. Run the Streamlit dashboard:
   ```bash
   streamlit run dashboard/app.py
   ```

---

## Environment Variables

See `.env.example` for all configuration options:
- `DATABASE_URL`: PostgreSQL connection string (`postgresql+psycopg://...`)
- `GROQ_API_KEY`: Groq API key for LLM generation
- `APP_ENV`: `development` | `test` | `production`
- `EMBEDDING_MODEL`: Default `sentence-transformers/all-MiniLM-L6-v2`
- `RAG_TOP_K`: Default `5`
- `RRF_K`: Default `60`
- `MIN_RECALL_AT_K`: CI/CD quality gate threshold (default `0.70`)

---

## API Endpoints

- `GET /api/v1/health` — Backend, database, and `pgvector` connectivity check
- `POST /api/v1/documents/ingest` — Upload & ingest PDF, TXT, or Markdown
- `GET /api/v1/documents` — List ingested documents
- `DELETE /api/v1/documents/{doc_id}` — Delete a document and its chunks
- `POST /api/v1/rag/query` — Hybrid retrieval + grounded Groq answer with citations
- `POST /api/v1/evaluation/seed` — Seed the default 18-question evaluation dataset
- `POST /api/v1/evaluation/run` — Execute evaluation and persist metrics
- `GET /api/v1/evaluation/runs` — List evaluation runs
- `GET /api/v1/evaluation/runs/{run_id}/compare` — Compare run against baseline

---

## Evaluation & CI/CD Quality Gate

RAGOps separates deterministic retrieval evaluation (`Recall@K`, `Precision@K`, `MRR`, `Hit Rate`) from optional LLM-based evaluation so CI/CD gates are fast and reproducible.

Run the CLI quality gate:
```bash
python -m app.evaluation.cli --top-k 5 --min-recall 0.70 --output eval_report.json
```
If `Recall@K` falls below `MIN_RECALL_AT_K` or regresses beyond tolerance from the baseline, the CLI exits with code `1`, failing the GitHub Actions workflow (`.github/workflows/ci-cd.yml`) before Docker build/deployment.

---

## Limitations

- Full-text search uses PostgreSQL `'english'` text search configuration.
- Live LLM generation requires a valid `GROQ_API_KEY`; deterministic retrieval evaluation runs without an API key.
