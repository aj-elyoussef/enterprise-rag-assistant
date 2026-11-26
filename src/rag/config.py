"""Central configuration. Every value can be overridden with an environment variable
(or a `.env` file) so the same code runs locally, in CI and in production."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # Models
    # Claude answers the questions (Anthropic API). Anthropic has no embeddings API,
    # so embeddings run locally with a free sentence-transformers model.
    chat_model: str = os.getenv("CHAT_MODEL", "claude-haiku-5-5")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Chunking: ~1000 chars keeps a paragraph or two together; overlap avoids
    # cutting a fact in half at a chunk boundary.
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Minimum cosine relevance (0-1) a chunk needs to be used as evidence.
    # Below this the assistant refuses WITHOUT calling the LLM. Tune per corpus.
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.30"))

    # Vector store
    persist_dir: Path = Path(os.getenv("PERSIST_DIR", str(ROOT / "vectorstore")))
    collection: str = os.getenv("COLLECTION_NAME", "enterprise_docs")


settings = Settings()
