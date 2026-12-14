"""Document loading for .txt, .md and .pdf files."""

from __future__ import annotations

from pathlib import Path

from .chunker import Chunk, chunk_text

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document(path: str | Path, chunk_size: int = 600, overlap: int = 120) -> list[Chunk]:
    """Load one document and return its chunks (with page numbers for PDFs)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        return _load_pdf(file_path, chunk_size, overlap)

    text = file_path.read_text(encoding="utf-8", errors="replace")
    return chunk_text(text, source=file_path.name, chunk_size=chunk_size, overlap=overlap)


def _load_pdf(file_path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    """Extract text page by page so citations can include the page number."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "PDF support needs the 'pypdf' package. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(file_path))
    chunks: list[Chunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # chunk_id keeps increasing across pages so every chunk is unique.
        chunks.extend(
            chunk_text(
                text,
                source=file_path.name,
                chunk_size=chunk_size,
                overlap=overlap,
                page=page_number,
                start_id=len(chunks),
            )
        )
    return chunks


def load_directory(directory: str | Path, chunk_size: int = 600, overlap: int = 120) -> list[Chunk]:
    """Load every supported document directly inside a folder (sorted by name)."""
    folder = Path(directory)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    chunks: list[Chunk] = []
    for file_path in sorted(folder.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            chunks.extend(load_document(file_path, chunk_size, overlap))
    return chunks
