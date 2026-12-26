import pytest
from app.ingestion.chunker import recursive_chunk_text
from app.ingestion.parser import clean_text, compute_content_hash, extract_text


def test_clean_text_removes_null_bytes_and_extra_whitespace():
    raw = "Hello\x00   world\r\n\r\n\r\nNext   line"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert cleaned == "Hello world\n\nNext line"


def test_compute_content_hash_deterministic():
    data = b"ragops test content"
    assert compute_content_hash(data) == compute_content_hash(data)
    assert len(compute_content_hash(data)) == 64


def test_extract_text_markdown_and_unsupported():
    text = extract_text("notes.md", b"# Title\n\nBody text.")
    assert text == "# Title\n\nBody text."
    with pytest.raises(ValueError):
        extract_text("archive.zip", b"123")


def test_recursive_chunk_text():
    long_text = " ".join(["sentence"] * 200)
    chunks = recursive_chunk_text(long_text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.token_count > 0 for c in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
