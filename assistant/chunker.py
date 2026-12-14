"""Text chunking utilities.

Long documents are split into smaller overlapping chunks before indexing.
Overlap matters: if an important sentence sits on a chunk boundary, the
neighbouring chunk still contains enough context to be retrieved.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    """One retrievable passage from a document."""

    text: str
    source: str          # file name the passage came from
    chunk_id: int        # position of this chunk inside its document
    page: int | None = None  # 1-based page number for PDFs, else None

    @property
    def citation(self) -> str:
        """Human-readable citation, e.g. 'notes.md, chunk 3' or 'book.pdf, page 2'."""
        if self.page is not None:
            return f"{self.source}, page {self.page}, chunk {self.chunk_id}"
        return f"{self.source}, chunk {self.chunk_id}"


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 600,
    overlap: int = 120,
    page: int | None = None,
    start_id: int = 0,
) -> list[Chunk]:
    """Split ``text`` into overlapping chunks of roughly ``chunk_size`` characters.

    Chunk boundaries are moved back to the nearest space so words are not
    cut in half. Empty / whitespace-only text produces no chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    # Collapse runs of whitespace so passages display cleanly.
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    chunk_id = start_id

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))

        # Avoid cutting a word in half (unless this is the final chunk).
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source, chunk_id=chunk_id, page=page))
            chunk_id += 1

        if end >= len(cleaned):
            break

        # Step forward, keeping `overlap` characters of context, then align
        # to the next word boundary so the next chunk starts cleanly.
        next_start = max(end - overlap, start + 1)
        next_space = cleaned.find(" ", next_start)
        start = next_space + 1 if next_space != -1 else next_start

    return chunks
