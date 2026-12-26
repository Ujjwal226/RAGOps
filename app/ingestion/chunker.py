from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    token_count: int


def recursive_chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
) -> list[TextChunk]:
    if not text.strip():
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    raw_chunks = _split_recursive(text, chunk_size, separators)
    merged = _merge_with_overlap(raw_chunks, chunk_size, chunk_overlap)

    return [
        TextChunk(
            chunk_index=idx,
            content=chunk,
            token_count=max(1, len(chunk.split())),
        )
        for idx, chunk in enumerate(merged)
        if chunk.strip()
    ]


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text]

    sep = separators[0]
    rest = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    results: list[str] = []
    current = ""

    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                results.append(current)
            if len(part) > chunk_size:
                results.extend(_split_recursive(part, chunk_size, rest))
                current = ""
            else:
                current = part

    if current:
        results.append(current)

    return results


def _merge_with_overlap(chunks: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap <= 0 or len(chunks) <= 1:
        return [c.strip() for c in chunks if c.strip()]

    merged: list[str] = []
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
        if i > 0 and merged:
            prev = merged[-1]
            overlap_text = prev[-chunk_overlap:].strip()
            if overlap_text and len(overlap_text) + 1 + len(chunk) <= chunk_size:
                chunk = f"{overlap_text} {chunk}"
        merged.append(chunk)
    return merged
