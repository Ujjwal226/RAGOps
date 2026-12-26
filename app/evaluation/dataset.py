SAMPLE_DOCUMENTS = [
    {
        "filename": "ragops_architecture.md",
        "content": (
            "# RAGOps Architecture\n\n"
            "RAGOps is a production Retrieval-Augmented Generation evaluation, observability, and continuous deployment platform. "
            "It uses FastAPI for the backend API, SQLAlchemy 2.0 with Alembic for database migrations, and PostgreSQL 18 with pgvector "
            "for storing document chunks and 384-dimensional embeddings.\n\n"
            "Hybrid retrieval combines semantic vector search using cosine distance in pgvector with PostgreSQL full-text keyword search "
            "using tsvector and plainto_tsquery. The two ranked lists are merged using Reciprocal Rank Fusion (RRF) with k=60, and then "
            "reranked using a Cross-Encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2).\n\n"
            "For LLM generation, RAGOps integrates with the Groq API using a provider abstraction that handles timeouts and errors gracefully. "
            "Every generated answer includes source citations referencing the exact retrieved document chunks."
        ),
    },
    {
        "filename": "evaluation_methodology.md",
        "content": (
            "# Evaluation Methodology & CI/CD Quality Gate\n\n"
            "RAGOps separates deterministic retrieval evaluation from optional LLM-based generation evaluation. "
            "Deterministic metrics include Recall@K, Precision@K, Mean Reciprocal Rank (MRR), and Hit Rate. "
            "These metrics are fast, reproducible, and require zero external LLM calls, making them ideal for CI/CD quality gates.\n\n"
            "Regression detection compares the current evaluation run against the latest baseline run and against configured thresholds "
            "such as MIN_RECALL_AT_K (default 0.70). If Recall@K falls below the threshold or regresses significantly from the baseline, "
            "the evaluation CLI exits with a non-zero status code, blocking deployment in GitHub Actions."
        ),
    },
    {
        "filename": "ingestion_pipeline.txt",
        "content": (
            "Document Ingestion Pipeline:\n"
            "RAGOps supports PDF, TXT, and Markdown files. During ingestion, raw bytes are hashed with SHA-256 to prevent duplicate "
            "document ingestion. Text is extracted, cleaned of null bytes and excessive whitespace, and split using a configurable "
            "recursive character text splitter (default chunk_size=500, chunk_overlap=50).\n"
            "Embeddings are generated using Sentence Transformers (all-MiniLM-L6-v2) and persisted alongside the chunk text and "
            "a generated PostgreSQL tsvector column for full-text search."
        ),
    },
]

SEED_QUESTIONS = [
    {
        "question": "What database and vector extension does RAGOps use?",
        "expected_answer": "RAGOps uses PostgreSQL 18 with the pgvector extension.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "Which web framework powers the RAGOps backend?",
        "expected_answer": "FastAPI powers the RAGOps backend API.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "How does hybrid retrieval combine vector and keyword search?",
        "expected_answer": "Hybrid retrieval combines semantic vector search and PostgreSQL full-text search using Reciprocal Rank Fusion (RRF).",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "What Cross-Encoder model is used for reranking?",
        "expected_answer": "RAGOps uses cross-encoder/ms-marco-MiniLM-L-6-v2 for reranking.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "What is the default RRF k parameter?",
        "expected_answer": "The default Reciprocal Rank Fusion parameter is k=60.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "Which LLM provider is integrated for answer generation?",
        "expected_answer": "RAGOps integrates with the Groq API for LLM generation.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "What dimension are the embeddings stored in pgvector?",
        "expected_answer": "The embeddings are 384-dimensional.",
        "source_filename": "ragops_architecture.md",
    },
    {
        "question": "What deterministic retrieval metrics does RAGOps compute?",
        "expected_answer": "RAGOps computes Recall@K, Precision@K, Mean Reciprocal Rank (MRR), and Hit Rate.",
        "source_filename": "evaluation_methodology.md",
    },
    {
        "question": "Why are deterministic metrics used for CI/CD quality gates?",
        "expected_answer": "They are fast, reproducible, and require zero external LLM calls.",
        "source_filename": "evaluation_methodology.md",
    },
    {
        "question": "What is the default MIN_RECALL_AT_K threshold?",
        "expected_answer": "The default MIN_RECALL_AT_K threshold is 0.70.",
        "source_filename": "evaluation_methodology.md",
    },
    {
        "question": "What happens in GitHub Actions if Recall@K falls below the threshold?",
        "expected_answer": "The evaluation CLI exits with a non-zero status code and blocks deployment.",
        "source_filename": "evaluation_methodology.md",
    },
    {
        "question": "How does regression detection work in RAGOps?",
        "expected_answer": "It compares the current evaluation run against the latest baseline run and configured thresholds.",
        "source_filename": "evaluation_methodology.md",
    },
    {
        "question": "What file formats are supported by the ingestion pipeline?",
        "expected_answer": "RAGOps supports PDF, TXT, and Markdown files.",
        "source_filename": "ingestion_pipeline.txt",
    },
    {
        "question": "How does RAGOps prevent duplicate document ingestion?",
        "expected_answer": "Raw bytes are hashed with SHA-256 to detect and prevent duplicate ingestion.",
        "source_filename": "ingestion_pipeline.txt",
    },
    {
        "question": "What are the default chunk_size and chunk_overlap values?",
        "expected_answer": "The default chunk_size is 500 and chunk_overlap is 50.",
        "source_filename": "ingestion_pipeline.txt",
    },
    {
        "question": "Which Sentence Transformers model is used for embeddings?",
        "expected_answer": "Sentence Transformers all-MiniLM-L6-v2 is used for embeddings.",
        "source_filename": "ingestion_pipeline.txt",
    },
    {
        "question": "How is full-text search indexed on document chunks?",
        "expected_answer": "A generated PostgreSQL tsvector column is persisted on document_chunks.",
        "source_filename": "ingestion_pipeline.txt",
    },
    {
        "question": "What ORM and migration tool does RAGOps use?",
        "expected_answer": "RAGOps uses SQLAlchemy 2.0 and Alembic for database migrations.",
        "source_filename": "ragops_architecture.md",
    },
]
