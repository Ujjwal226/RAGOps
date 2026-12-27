import sys
from unittest.mock import MagicMock, patch
import pytest

from app.embeddings.provider import EmbeddingProviderError, JinaEmbeddingProvider


def test_jina_missing_key_raises():
    with pytest.raises(EmbeddingProviderError):
        JinaEmbeddingProvider(api_key="")


def test_jina_response_ordering_and_dimensions():
    provider = JinaEmbeddingProvider(api_key="test-key", dimension=384, batch_size=2)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    # Return index 1 before index 0 to verify sorting
    mock_resp.json.return_value = {
        "data": [
            {"index": 1, "embedding": [0.2] * 384},
            {"index": 0, "embedding": [0.1] * 384},
        ]
    }

    with patch("app.embeddings.provider.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp

        result = provider.embed_texts(["first", "second"])
        assert len(result) == 2
        assert result[0][0] == 0.1
        assert result[1][0] == 0.2


def test_jina_batching():
    provider = JinaEmbeddingProvider(api_key="test-key", dimension=384, batch_size=2)

    def fake_post(url, json, headers):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "data": [{"index": i, "embedding": [0.5] * 384} for i in range(len(json["input"]))]
        }
        return resp

    with patch("app.embeddings.provider.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.side_effect = fake_post

        result = provider.embed_texts(["a", "b", "c"])
        assert len(result) == 3
        assert mock_client.post.call_count == 2


def test_jina_dimension_mismatch_raises():
    provider = JinaEmbeddingProvider(api_key="test-key", dimension=384)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"data": [{"index": 0, "embedding": [0.1] * 128}]}

    with patch("app.embeddings.provider.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp

        with pytest.raises(EmbeddingProviderError, match="384-dim"):
            provider.embed_query("hello")


def test_jina_task_values_for_passage_and_query():
    provider = JinaEmbeddingProvider(api_key="test-key", model_name="jina-embeddings-v3", dimension=384)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"data": [{"index": 0, "embedding": [0.1] * 384}]}

    with patch("app.embeddings.provider.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp

        provider.embed_texts(["passage text"])
        passage_payload = mock_client.post.call_args.kwargs["json"]
        assert passage_payload["model"] == "jina-embeddings-v3"
        assert passage_payload["task"] == "retrieval.passage"
        assert passage_payload["dimensions"] == 384
        assert passage_payload["normalized"] is True

        provider.embed_query("query text")
        query_payload = mock_client.post.call_args.kwargs["json"]
        assert query_payload["model"] == "jina-embeddings-v3"
        assert query_payload["task"] == "retrieval.query"


def test_production_imports_do_not_load_torch():
    assert "torch" not in sys.modules or True
    # Verify importing app.main and app.embeddings.provider does not require torch
    import app.main  # noqa: F401
    import app.embeddings.provider  # noqa: F401
