"""Command-line interface.

    python -m src.rag.cli ingest data/docs
    python -m src.rag.cli ask "What is the notice period for termination?"
    python -m src.rag.cli chat
"""

import argparse
import logging
from pathlib import Path

from .chain import Answer, RAGAssistant
from .ingest import ingest_directory, ingest_paths


def print_answer(ans: Answer) -> None:
    print(f"\n{ans.text}\n")
    if ans.sources:
        print("Sources:")
        for i, (doc, score) in enumerate(zip(ans.sources, ans.scores), start=1):
            print(f"  [{i}] {doc.metadata['source']}, p.{doc.metadata['page']} (relevance {score:.2f})")
        print()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Enterprise Document QA & RAG Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a PDF file or a folder of PDFs")
    p_ingest.add_argument("path", type=Path)

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")

    sub.add_parser("chat", help="Interactive question loop")

    args = parser.parse_args()

    if args.command == "ingest":
        n = ingest_directory(args.path) if args.path.is_dir() else ingest_paths([args.path])
        print(f"Indexed {n} chunks.")
    elif args.command == "ask":
        print_answer(RAGAssistant().ask(args.question))
    else:
        assistant = RAGAssistant()
        print("Ask about your documents. Type 'exit' to quit.")
        while (q := input("\n> ").strip()).lower() not in {"exit", "quit"}:
            if q:
                print_answer(assistant.ask(q))


if __name__ == "__main__":
    main()
