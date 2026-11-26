"""Offline unit tests (no API key or network needed)."""

from langchain_core.documents import Document

from src.rag.chain import NOT_FOUND, format_context
from src.rag.ingest import chunk_id, split_documents


def make_doc(text: str, page: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": "policy.pdf", "page": page})


def test_split_respects_chunk_size_and_keeps_metadata():
    doc = make_doc("Sentence about policy. " * 200)
    chunks = split_documents([doc])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert all(c.metadata["source"] == "policy.pdf" and c.metadata["page"] == 1 for c in chunks)


def test_chunk_id_is_deterministic_and_content_sensitive():
    a, b = make_doc("same text"), make_doc("same text")
    assert chunk_id(a) == chunk_id(b)
    assert chunk_id(a) != chunk_id(make_doc("different text"))
    assert chunk_id(a) != chunk_id(make_doc("same text", page=2))


def test_format_context_numbers_passages_with_sources():
    ctx = format_context([make_doc("Alpha", 3), make_doc("Beta", 7)])
    assert "[1] (source: policy.pdf, page 3)" in ctx
    assert "[2] (source: policy.pdf, page 7)" in ctx


def test_not_found_message_is_stable():
    assert NOT_FOUND.startswith("I couldn't find")
