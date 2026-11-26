# 📄 Enterprise Document QA & RAG Assistant

Ask questions about your own PDFs (policies, contracts, manuals, reports) and get **cited, grounded answers**. If the documents don't contain the answer, the assistant says so instead of making something up.

Built with **LangChain**, local **sentence-transformer embeddings**, **ChromaDB** and **Claude** via the **Anthropic API** (Claude Haiku by default), with a Streamlit chat UI and a CLI.

> Anthropic does not offer an embeddings API, so documents are embedded locally with `all-MiniLM-L6-v2` (free, no second API key, and your PDF text is never sent to an embedding service). Only the retrieved passages and the question are sent to Claude.

## How it works

```
 PDFs ──► PyPDFLoader ──► RecursiveCharacterTextSplitter ──► Embeddings ──► Chroma (persistent)
                                                                                 │
 Question ──► Embed ──► Top-k similarity search ──► Relevance threshold gate ◄───┘
                                                          │
                                       passes ──► Grounded prompt + LLM (temp 0) ──► Answer + citations
                                       fails  ──► "I couldn't find this in the provided documents."
```

1. **Ingest**: each PDF page is loaded, split into ~1000-character overlapping chunks, embedded, and stored with its file name and page number. Chunk IDs are content hashes, so re-indexing a file never creates duplicates.
2. **Retrieve**: the question is embedded and the top-k most similar chunks are fetched with cosine relevance scores.
3. **Generate**: only chunks above the relevance threshold are sent to the LLM under a strict prompt that forces citations like `[1]`, `[2]`.

## How hallucination is reduced

| Layer | Technique | Where |
|---|---|---|
| 1 | **Grounded prompt**: answer only from numbered passages, cite every claim, use a fixed refusal sentence when evidence is missing | `chain.py` |
| 2 | **Temperature 0**: removes creative variation | `chain.py` |
| 3 | **Retrieval gate**: if no chunk clears the relevance threshold, the LLM is never called, so it cannot invent an answer | `chain.py` |
| 4 | **Honest refusals**: a model-side "not found" is detected and flagged as ungrounded in the UI | `chain.py`, `app.py` |
| 5 | **Verifiable citations**: every answer shows file name, page and relevance score so a human can check the source | `app.py`, `cli.py` |
| 6 | **Overlapping, paragraph-aware chunks**: facts are less likely to be cut in half, so retrieved context is complete | `ingest.py` |

These layers lower the risk of hallucination; they don't eliminate it. Always verify high-stakes answers against the cited page.

## Project structure

```
enterprise-rag-assistant/
├── app.py                     # Streamlit chat UI
├── src/rag/
│   ├── config.py              # settings via env vars
│   ├── ingest.py              # load -> chunk -> embed -> store
│   ├── chain.py               # retrieval gate + grounded generation
│   └── cli.py                 # ingest / ask / chat commands
├── evaluation/
│   ├── evaluate.py            # answer accuracy + correct-refusal rate
│   └── questions.example.json
├── tests/test_ingest.py       # offline unit tests
├── data/docs/                 # put your PDFs here (git-ignored)
├── requirements.txt
└── .env.example
```

## Quick start

```bash
git clone https://github.com/<your-username>/enterprise-rag-assistant.git
cd enterprise-rag-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

**Web UI**

```bash
streamlit run app.py
```

Upload PDFs in the sidebar, click **Index documents**, then ask questions.

**Command line**

```bash
python -m src.rag.cli ingest data/docs
python -m src.rag.cli ask "What is the notice period for termination?"
python -m src.rag.cli chat
```

## Evaluate hallucination behaviour

Edit `evaluation/questions.example.json` to match your own PDFs (mix of in-scope and out-of-scope questions), then:

```bash
python -m evaluation.evaluate evaluation/questions.example.json
```

It reports how many in-scope questions were answered correctly and how many out-of-scope questions were correctly refused.

## Tests

```bash
pytest
```

The tests cover chunking, deterministic IDs and context formatting, and need no API key.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CHAT_MODEL` | `claude-haiku-5-5` | Claude model used for answers (try `claude-sonnet-5-5` for harder documents) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model (downloaded on first run) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking |
| `TOP_K` | `4` | Passages retrieved per question |
| `RELEVANCE_THRESHOLD` | `0.30` | Minimum cosine relevance to count as evidence. Raise it for stricter answers, lower it if good questions get refused. |

## Limitations and next steps

- Text-based PDFs only; scanned pages are skipped (add OCR such as Tesseract to support them).
- Single-turn answers; follow-up questions don't use chat history yet.
- Ideas: hybrid search (BM25 + vectors), a cross-encoder reranker, MMR for diverse results, per-user document access control, and swapping in a local model (Ollama) for fully private deployments.

## License

MIT
