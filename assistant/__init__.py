"""AI Study Assistant package: chunking, loading, TF-IDF retrieval."""

from .chunker import Chunk, chunk_text
from .engine import Answer, StudyAssistant, format_answer
from .retriever import SearchResult, TfidfRetriever

__all__ = [
    "Answer",
    "Chunk",
    "SearchResult",
    "StudyAssistant",
    "TfidfRetriever",
    "chunk_text",
    "format_answer",
]
