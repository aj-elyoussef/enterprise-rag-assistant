"""Streamlit UI: upload PDFs, index them, and chat with citations.

Run with:  streamlit run app.py
"""

import tempfile
from pathlib import Path

import streamlit as st

from src.rag.chain import RAGAssistant
from src.rag.config import settings
from src.rag.ingest import ingest_paths

st.set_page_config(page_title="Enterprise Document QA", page_icon="📄")
st.title("📄 Enterprise Document QA")
st.caption("Answers come only from your uploaded PDFs, with page-level citations.")


@st.cache_resource
def get_assistant() -> RAGAssistant:
    return RAGAssistant()


with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index documents", disabled=not uploads):
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Embedding and indexing..."):
            paths = []
            for f in uploads:
                p = Path(tmp) / f.name
                p.write_bytes(f.getbuffer())
                paths.append(p)
            n = ingest_paths(paths)
        st.success(f"Indexed {n} chunks.")
    st.divider()
    st.caption(f"Model: {settings.chat_model}")
    st.caption(f"Relevance threshold: {settings.relevance_threshold}")

st.header("2. Ask a question")
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        for line in msg.get("sources", []):
            st.caption(line)

if question := st.chat_input("e.g. What does the policy say about remote work?"):
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), st.spinner("Searching documents..."):
        ans = get_assistant().ask(question)
        st.markdown(ans.text)
        sources = [
            f"[{i}] {d.metadata['source']}, page {d.metadata['page']} (relevance {s:.2f})"
            for i, (d, s) in enumerate(zip(ans.sources, ans.scores), start=1)
        ]
        for line in sources:
            st.caption(line)
        if not ans.grounded:
            st.caption("⚠️ No supporting evidence found, so no answer was generated.")

    st.session_state.history.append({"role": "assistant", "text": ans.text, "sources": sources})
