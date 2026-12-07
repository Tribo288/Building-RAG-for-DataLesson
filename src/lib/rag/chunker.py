"""Text cleaning and chunking helpers for the RAG ingestion pipeline."""

import re
from dataclasses import dataclass
from typing import List, Optional


_BOUNDARIES = (
    re.compile(r"\n[ \t]*\n+"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)


@dataclass(frozen=True)
class TextChunk:
    """A chunk and its character offsets within the cleaned source text."""

    index: int
    text: str
    start_char: int
    end_char: int


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = text.replace("\ufeff", "").replace("\x00", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [
        re.sub(r"[^\S\n]+", " ", line).strip()
        for line in normalized.split("\n")
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _find_boundary(text: str, start: int, end: int, min_end: int) -> Optional[int]:
    for pattern in _BOUNDARIES:
        boundary = None
        for match in pattern.finditer(text, start, end):
            if match.start() >= min_end:
                boundary = match.start()
        if boundary is not None:
            return boundary
    return None


def chunk_text(
    text: str,
    max_chars: int = 1000,
    overlap_chars: int = 150,
) -> List[TextChunk]:
    """Split cleaned text into bounded chunks with optional character overlap.

    Chunk offsets refer to the cleaned text returned by :func:`clean_text`.
    Sentence boundary detection is heuristic; ``max_chars`` is not a token limit.
    """
    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise TypeError("max_chars must be an integer")
    if not isinstance(overlap_chars, int) or isinstance(overlap_chars, bool):
        raise TypeError("overlap_chars must be an integer")
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between zero and max_chars - 1")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: List[TextChunk] = []
    start = 0

    while start < len(cleaned):
        hard_end = min(start + max_chars, len(cleaned))
        end = hard_end

        if hard_end < len(cleaned):
            min_end = start + max(1, max_chars // 2)
            end = _find_boundary(cleaned, start, hard_end, min_end) or hard_end

        while end > start and cleaned[end - 1].isspace():
            end -= 1

        if end == start:
            end = hard_end

        chunks.append(
            TextChunk(
                index=len(chunks),
                text=cleaned[start:end],
                start_char=start,
                end_char=end,
            )
        )

        if end == len(cleaned):
            break

        overlap = min(overlap_chars, (end - start) // 2)
        next_start = end - overlap
        if overlap:
            next_whitespace = re.search(r"\s", cleaned[next_start:end])
            if next_whitespace:
                next_start += next_whitespace.end()
            else:
                next_start = end

        while next_start < len(cleaned) and cleaned[next_start].isspace():
            next_start += 1
        start = max(next_start, start + 1)

    return chunks
