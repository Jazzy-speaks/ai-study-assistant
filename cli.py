"""Command-line interface for the AI Study Assistant.

Examples:
    python cli.py --question "What is overfitting?"
    python cli.py --docs sample_notes my_notes.pdf --question "What is a neural network?"
    python cli.py            # interactive mode: type questions, 'quit' to exit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from assistant import StudyAssistant, format_answer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS = [str(BASE_DIR / "sample_notes")]


def build_assistant(paths: list[str]) -> StudyAssistant:
    assistant = StudyAssistant()
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            added = assistant.add_directory(path)
        elif path.is_file():
            added = assistant.add_document(path)
        else:
            raise SystemExit(f"Error: path not found: {raw_path}")
        print(f"Loaded {raw_path} ({added} chunks)")
    return assistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions over your study documents.")
    parser.add_argument("--docs", nargs="+", default=DEFAULT_DOCS,
                        help="Files (.txt/.md/.pdf) or folders to load "
                             "(default: sample_notes folder)")
    parser.add_argument("--question", "-q", help="Ask one question and exit")
    parser.add_argument("--top-k", type=int, default=3,
                        help="How many passages to return (default: 3)")
    args = parser.parse_args(argv)

    assistant = build_assistant(args.docs)
    print(f"Ready: {assistant.document_count} document(s), "
          f"{assistant.chunk_count} chunks indexed.\n")

    if args.question:
        print(format_answer(assistant.ask(args.question, top_k=args.top_k)))
        return 0

    # Interactive mode
    print("Ask a question about your documents. Type 'quit' to exit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit"}:
            return 0
        if question:
            print("\n" + format_answer(assistant.ask(question, top_k=args.top_k)))


if __name__ == "__main__":
    sys.exit(main())
