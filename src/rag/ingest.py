"""Ingestion pipeline: PDF -> pages -> chunks -> embeddings -> Chroma vector store."""

import hashlib
import logging
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

log = logging.getLogger(__name__)


def get_vector_store() -> Chroma:
    """Open (or create) the persistent Chroma collection.

    Cosine distance is set explicitly so relevance scores fall in 0-1, which is
    what the retrieval threshold in `chain.py` relies on.
    """
    return Chroma(
        collection_name=settings.collection,
        embedding_function=HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        ),
        persist_directory=str(settings.persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_pdf(path: Path) -> list[Document]:
    """Load one PDF as one Document per page, tagged with a clean file name."""
    pages = PyPDFLoader(str(path)).load()
    kept = []
    for page in pages:
        if not page.page_content.strip():
            # Typically a scanned image page: needs OCR, which this project skips.
            log.warning("No text on %s page %s (scanned?) - skipped", path.name, page.metadata.get("page"))
            continue
        page.metadata["source"] = path.name
        # PyPDF pages are 0-indexed; humans cite from 1.
        page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
        kept.append(page)
    return kept


def split_documents(docs: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # prefer paragraph, then sentence breaks
    )
    return splitter.split_documents(list(docs))


def chunk_id(chunk: Document) -> str:
    """Deterministic ID so re-ingesting the same file updates rather than duplicates."""
    raw = f"{chunk.metadata['source']}|{chunk.metadata['page']}|{chunk.page_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def ingest_paths(paths: Iterable[Path]) -> int:
    """Ingest PDFs into the vector store. Returns the number of chunks stored."""
    docs: list[Document] = []
    for path in paths:
        path = Path(path)
        if path.suffix.lower() != ".pdf":
            log.warning("Skipping non-PDF file: %s", path)
            continue
        docs.extend(load_pdf(path))

    chunks = split_documents(docs)
    if not chunks:
        return 0

    get_vector_store().add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    log.info("Stored %d chunks from %d pages", len(chunks), len(docs))
    return len(chunks)


def ingest_directory(directory: Path) -> int:
    return ingest_paths(sorted(Path(directory).glob("*.pdf")))
