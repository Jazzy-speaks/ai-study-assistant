"""StudyAssistant: the small facade that ties loading + retrieval together.

Both the CLI (cli.py) and the Flask web UI (app.py) talk only to this class,
so the core logic lives in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk, chunk_text
from .loader import load_directory, load_document
from .retriever import SearchResult, TfidfRetriever


@dataclass
class Answer:
    question: str
    results: list[SearchResult]

    @property
    def found(self) -> bool:
        return bool(self.results)


class StudyAssistant:
    """Load study documents, then answer questions with cited passages."""

    def __init__(self, chunk_size: int = 600, overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._retriever: TfidfRetriever | None = None

    # -- adding documents -------------------------------------------------
    def add_document(self, path: str | Path) -> int:
        """Add one .txt/.md/.pdf file. Returns how many chunks were added."""
        new_chunks = load_document(path, self.chunk_size, self.overlap)
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def add_directory(self, directory: str | Path) -> int:
        """Add every supported document in a folder."""
        new_chunks = load_directory(directory, self.chunk_size, self.overlap)
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def add_text(self, text: str, source: str = "pasted-text") -> int:
        """Add raw text directly (useful for tests and demos)."""
        new_chunks = chunk_text(text, source=source,
                                chunk_size=self.chunk_size, overlap=self.overlap)
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def _rebuild_index(self) -> None:
        # Rebuilding TF-IDF on every add is fine at study-notes scale and
        # keeps the code simple and always consistent.
        self._retriever = TfidfRetriever(self.chunks)

    # -- asking questions ---------------------------------------------------
    def ask(self, question: str, top_k: int = 3) -> Answer:
        if self._retriever is None:
            return Answer(question=question, results=[])
        return Answer(question=question,
                      results=self._retriever.search(question, top_k=top_k))

    @property
    def document_count(self) -> int:
        return len({chunk.source for chunk in self.chunks})

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def format_answer(answer: Answer) -> str:
    """Render an Answer as plain text for the terminal."""
    if not answer.found:
        return ("No matching passage found in the loaded documents. "
                "Try rephrasing with keywords from your notes.")

    lines = [f"Top {len(answer.results)} matching passage(s) for: {answer.question}", ""]
    for rank, result in enumerate(answer.results, start=1):
        lines.append(f"[{rank}] Similarity: {result.similarity_percent}%  |  Source: {result.chunk.citation}")
        lines.append(result.chunk.text)
        lines.append("")
    lines.append("Note: passages are quoted from your documents; similarity is a "
                 "TF-IDF cosine score, not a correctness probability.")
    return "\n".join(lines)
