import os
import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
API = f"{BACKEND_URL}/api/v1"

st.set_page_config(page_title="RAGOps Dashboard", page_icon="📊", layout="wide")
st.title("RAGOps — Production RAG Evaluation & Observability")


def api_get(path: str):
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{API}{path}")
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, **kwargs):
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API}{path}", **kwargs)
        resp.raise_for_status()
        return resp.json()


def api_delete(path: str):
    with httpx.Client(timeout=30.0) as client:
        resp = client.delete(f"{API}{path}")
        resp.raise_for_status()


section = st.sidebar.radio(
    "Navigation",
    ["Overview", "Documents", "RAG Playground", "Evaluation", "Experiments", "System Health"],
)

if section == "Overview":
    st.header("Overview")
    try:
        health = api_get("/health")
        docs = api_get("/documents")
        runs = api_get("/evaluation/runs?limit=10")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("System Status", health["status"].upper())
        col2.metric("Documents", len(docs))
        col3.metric("Evaluation Runs", len(runs))
        if runs:
            latest = runs[0]
            col4.metric("Latest Recall@K", f"{latest['recall_at_k']:.3f}")
        else:
            col4.metric("Latest Recall@K", "N/A")

        if runs:
            st.subheader("Latest Evaluation Summary")
            st.json(runs[0])
    except Exception as exc:
        st.error(f"Failed to load overview from backend: {exc}")

elif section == "Documents":
    st.header("Document Management")
    uploaded = st.file_uploader("Upload PDF, TXT, or Markdown", type=["pdf", "txt", "md", "markdown"])
    if uploaded and st.button("Ingest Document"):
        try:
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
            res = api_post("/documents/ingest", files=files)
            if res.get("duplicate"):
                st.warning(res["message"])
            else:
                st.success(res["message"])
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    st.subheader("Ingested Documents")
    try:
        docs = api_get("/documents")
        if not docs:
            st.info("No documents ingested yet.")
        for doc in docs:
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
            c1.write(f"**{doc['filename']}**")
            c2.write(f"Chunks: {doc['chunk_count']}")
            c3.write(f"Chars: {doc['char_count']}")
            if c4.button("Delete", key=f"del_{doc['id']}"):
                api_delete(f"/documents/{doc['id']}")
                st.rerun()
    except Exception as exc:
        st.error(f"Failed to list documents: {exc}")

elif section == "RAG Playground":
    st.header("RAG Playground")
    question = st.text_area("Ask a question grounded in your ingested documents:")
    col1, col2 = st.columns(2)
    top_k = col1.slider("Top-K", min_value=1, max_value=20, value=5)
    use_reranker = col2.checkbox("Use Cross-Encoder Reranker", value=True)

    if st.button("Submit Query") and question.strip():
        try:
            res = api_post(
                "/rag/query",
                json={"question": question.strip(), "top_k": top_k, "use_reranker": use_reranker},
            )
            st.subheader("Answer")
            st.write(res["answer"])
            st.subheader("Citations")
            if not res["citations"]:
                st.info("No citations returned.")
            for idx, cit in enumerate(res["citations"], start=1):
                with st.expander(f"[Source {idx}] {cit['filename']} (chunk {cit['chunk_index']}, score={cit['score']:.4f})"):
                    st.write(cit["excerpt"])
        except Exception as exc:
            st.error(f"Query failed: {exc}")

elif section == "Evaluation":
    st.header("Evaluation Engine")
    if st.button("Seed Default 18-Question Dataset"):
        try:
            ds = api_post("/evaluation/seed")
            st.success(f"Dataset ready: {ds['name']} ({ds['question_count']} questions)")
        except Exception as exc:
            st.error(f"Seed failed: {exc}")

    try:
        datasets = api_get("/evaluation/datasets")
        if datasets:
            ds_map = {f"{d['name']} ({d['question_count']} questions)": d["id"] for d in datasets}
            selected_label = st.selectbox("Select Dataset", list(ds_map.keys()))
            exp_name = st.text_input("Experiment Name", value="manual-eval")
            top_k = st.slider("Eval Top-K", 1, 20, 5)
            is_baseline = st.checkbox("Mark as Baseline", value=False)

            if st.button("Run Evaluation"):
                run = api_post(
                    "/evaluation/run",
                    json={
                        "dataset_id": ds_map[selected_label],
                        "experiment_name": exp_name,
                        "top_k": top_k,
                        "is_baseline": is_baseline,
                    },
                )
                st.success(f"Run completed! Passed Gate: {run['passed_gate']}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Recall@K", f"{run['recall_at_k']:.3f}")
                m2.metric("Precision@K", f"{run['precision_at_k']:.3f}")
                m3.metric("MRR", f"{run['mrr']:.3f}")
                m4.metric("Hit Rate", f"{run['hit_rate']:.3f}")
        else:
            st.info("No evaluation datasets found. Click 'Seed Default 18-Question Dataset' above.")
    except Exception as exc:
        st.error(f"Evaluation error: {exc}")

elif section == "Experiments":
    st.header("Experiments & Run Comparison")
    try:
        runs = api_get("/evaluation/runs?limit=50")
        if not runs:
            st.info("No evaluation runs recorded yet.")
        else:
            st.dataframe(
                [
                    {
                        "id": r["id"],
                        "top_k": r["top_k"],
                        "recall_at_k": round(r["recall_at_k"], 4),
                        "precision_at_k": round(r["precision_at_k"], 4),
                        "mrr": round(r["mrr"], 4),
                        "hit_rate": round(r["hit_rate"], 4),
                        "is_baseline": r["is_baseline"],
                        "passed_gate": r["passed_gate"],
                        "created_at": r["created_at"],
                    }
                    for r in runs
                ],
                use_container_width=True,
            )
            run_ids = [r["id"] for r in runs]
            selected_run = st.selectbox("Compare Run Against Baseline", run_ids)
            if st.button("Compare"):
                comp = api_get(f"/evaluation/runs/{selected_run}/compare")
                st.json(comp)
    except Exception as exc:
        st.error(f"Failed to load experiments: {exc}")

elif section == "System Health":
    st.header("System Health")
    try:
        health = api_get("/health")
        st.json(health)
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")
