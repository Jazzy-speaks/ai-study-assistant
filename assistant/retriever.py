"""TF-IDF retrieval: find the chunks most similar to a question.

How it works (no LLM / API key needed):
1. Each chunk is converted to a TF-IDF vector. Words that are rare across
   the whole collection get a higher weight than common words.
2. The question is converted to a vector in the same space.
3. Cosine similarity ranks chunks: 1.0 = identical word direction,
   0.0 = no shared meaningful words.

The similarity score is shown to the user as a *similarity* percentage.
It is not a probability that the answer is correct.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, 0.0 - 1.0

    @property
    def similarity_percent(self) -> float:
        return round(self.score * 100, 1)


class TfidfRetriever:
    """Index a list of chunks and search them by question text."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # (1, 2) n-grams means single words AND two-word phrases are indexed,
        # so "neural network" matches better than "neural" + "network" alone.
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = None
        if chunks:
            try:
                self._matrix = self.vectorizer.fit_transform([c.text for c in chunks])
            except ValueError:
                # Happens when every chunk is only stop-words / punctuation.
                self._matrix = None

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Return up to ``top_k`` chunks with similarity > 0, best first."""
        if not question.strip() or self._matrix is None or top_k <= 0:
            return []

        question_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(question_vector, self._matrix)[0]

        ranked = sorted(
            (SearchResult(chunk=chunk, score=float(score))
             for chunk, score in zip(self.chunks, scores) if score > 0),
            key=lambda result: result.score,
            reverse=True,
        )
        return ranked[:top_k]
