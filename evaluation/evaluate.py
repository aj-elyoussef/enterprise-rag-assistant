"""Tiny evaluation harness for hallucination behaviour.

Measures two things against your own indexed PDFs:
  * answer rate on in-scope questions (answers must contain an expected keyword)
  * refusal rate on out-of-scope questions (the assistant should decline)

    python -m evaluation.evaluate evaluation/questions.example.json
"""

import json
import sys
from pathlib import Path

from src.rag.chain import RAGAssistant


def main(path: str) -> None:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    assistant = RAGAssistant()

    in_scope = [c for c in cases if c["in_scope"]]
    out_scope = [c for c in cases if not c["in_scope"]]

    correct = 0
    for c in in_scope:
        ans = assistant.ask(c["question"])
        ok = ans.grounded and any(k.lower() in ans.text.lower() for k in c["expected_keywords"])
        correct += ok
        print(f"[{'PASS' if ok else 'FAIL'}] in-scope : {c['question']}")

    refused = 0
    for c in out_scope:
        ans = assistant.ask(c["question"])
        ok = not ans.grounded
        refused += ok
        print(f"[{'PASS' if ok else 'FAIL'}] out-scope: {c['question']}")

    print("\n--- Summary ---")
    if in_scope:
        print(f"Answer accuracy (keyword match): {correct}/{len(in_scope)}")
    if out_scope:
        print(f"Correct refusals (no hallucination): {refused}/{len(out_scope)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "evaluation/questions.example.json")
