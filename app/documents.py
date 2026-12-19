"""Read PDFs and cut their text into overlapping chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    """A small piece of a document plus where it came from."""

    text: str
    source: str  # file name
    page: int  # 1-based page number


def read_pdf_pages(path: str | Path) -> list[str]:
    """Return the plain text of every page in a PDF."""
    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Split text into windows of `chunk_words` words that overlap by `overlap` words.

    Overlap keeps a sentence that crosses a border visible in both chunks.
    """
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    words = [w for w in words if w]
    step = chunk_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def pdf_to_chunks(
    path: str | Path, chunk_words: int = 120, overlap: int = 30, source: str | None = None
) -> list[Chunk]:
    """Read a PDF and return its chunks, each tagged with file name and page."""
    name = source or Path(path).name
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(read_pdf_pages(path), start=1):
        for piece in chunk_text(page_text, chunk_words, overlap):
            chunks.append(Chunk(text=piece, source=name, page=page_no))
    return chunks
