"""Tests for PDF reading and chunking."""

import pytest

from app.documents import chunk_text, pdf_to_chunks
from tests.conftest import SAMPLE_PDF


def test_chunks_overlap_and_cover_all_words() -> None:
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_text(" ".join(words), chunk_words=10, overlap=3)
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]  # overlap kept
    assert chunks[-1].split()[-1] == "w24"  # nothing lost at the end


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=5, overlap=5)


def test_sample_pdf_chunks_have_source_and_page() -> None:
    chunks = pdf_to_chunks(SAMPLE_PDF, chunk_words=40, overlap=10)
    assert len(chunks) > 10
    assert {c.source for c in chunks} == {"optimization_notes.pdf"}
    assert min(c.page for c in chunks) == 1
