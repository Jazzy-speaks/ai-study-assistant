"""Tests for text chunking."""

import pytest

from assistant.chunker import chunk_text


def test_empty_text_produces_no_chunks():
    assert chunk_text("", source="a.txt") == []
    assert chunk_text("   \n  ", source="a.txt") == []


def test_short_text_is_one_chunk_with_citation():
    chunks = chunk_text("Neural networks learn from data.", source="notes.md")
    assert len(chunks) == 1
    assert chunks[0].source == "notes.md"
    assert chunks[0].citation == "notes.md, chunk 0"


def test_long_text_splits_into_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, source="long.txt", chunk_size=200, overlap=50)
    assert len(chunks) > 1
    # Chunk ids increase in order.
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    # Overlap: the start of chunk 2 already appeared inside chunk 1.
    first_words_of_second = chunks[1].text.split()[:3]
    assert all(word in chunks[0].text for word in first_words_of_second)
    # No chunk is wildly larger than the requested size.
    assert all(len(c.text) <= 200 for c in chunks)


def test_pdf_chunk_citation_includes_page():
    chunks = chunk_text("Page content here.", source="book.pdf", page=2)
    assert chunks[0].citation == "book.pdf, page 2, chunk 0"


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("some text", source="a.txt", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_text("some text", source="a.txt", chunk_size=0)
