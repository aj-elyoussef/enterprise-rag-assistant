"""Retrieval-augmented answering with several layers of hallucination control."""

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic

from .config import settings
from .ingest import get_vector_store

NOT_FOUND = "I couldn't find this in the provided documents."

# Hallucination control #1: a strict, grounded prompt.
SYSTEM_PROMPT = f"""You are a document question-answering assistant for an enterprise.

Rules:
1. Answer ONLY using the numbered context passages below. Never use outside knowledge.
2. If the passages do not contain the answer, reply with exactly: "{NOT_FOUND}"
3. Cite the passages you used inline as [1], [2], etc. Every factual statement needs a citation.
4. If the passages only partly answer the question, give the supported part and say what is missing.
5. Be concise. Do not speculate or guess.

Context passages:
{{context}}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


@dataclass
class Answer:
    text: str
    grounded: bool  # False when the assistant declined to answer
    sources: list[Document] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {d.metadata['source']}, page {d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


class RAGAssistant:
    def __init__(self) -> None:
        self.store = get_vector_store()
        # Hallucination control #2: temperature 0 for deterministic, non-creative output.
        llm = ChatAnthropic(model=settings.chat_model, temperature=0, max_tokens=1024)
        self.chain = PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str) -> tuple[list[Document], list[float]]:
        """Top-k similarity search, then drop anything below the relevance threshold."""
        results = self.store.similarity_search_with_relevance_scores(question, k=settings.top_k)
        kept = [(d, s) for d, s in results if s >= settings.relevance_threshold]
        return [d for d, _ in kept], [s for _, s in kept]

    def ask(self, question: str) -> Answer:
        docs, scores = self.retrieve(question)

        # Hallucination control #3: retrieval gate. No relevant evidence means no LLM call,
        # so the model never gets the chance to invent an answer.
        if not docs:
            return Answer(text=NOT_FOUND, grounded=False)

        text = self.chain.invoke({"context": format_context(docs), "question": question}).strip()

        # Hallucination control #4: the model may still decline; surface that honestly.
        if NOT_FOUND in text:
            return Answer(text=NOT_FOUND, grounded=False)

        return Answer(text=text, grounded=True, sources=docs, scores=scores)
