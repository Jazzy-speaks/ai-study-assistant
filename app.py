"""Flask web UI for the AI Study Assistant.

Run it with:  python app.py   then open http://127.0.0.1:5000

Routes:
    GET  /          search page (form + results)
    POST /ask       form submission from the search page
    POST /api/ask   JSON API: {"question": "...", "top_k": 3}
    GET  /health    simple status check (documents / chunks loaded)
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from assistant import StudyAssistant

BASE_DIR = Path(__file__).resolve().parent


def create_app(docs_dir: str | Path | None = None) -> Flask:
    """App factory - tests use this with Flask's test_client (no real server)."""
    app = Flask(__name__)

    assistant = StudyAssistant()
    assistant.add_directory(docs_dir or (BASE_DIR / "sample_notes"))
    app.config["ASSISTANT"] = assistant

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            question="",
            results=None,
            document_count=assistant.document_count,
            chunk_count=assistant.chunk_count,
        )

    @app.post("/ask")
    def ask_form():
        question = request.form.get("question", "").strip()
        answer = assistant.ask(question, top_k=3) if question else None
        return render_template(
            "index.html",
            question=question,
            results=answer.results if answer else [],
            document_count=assistant.document_count,
            chunk_count=assistant.chunk_count,
        )

    @app.post("/api/ask")
    def ask_api():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        if not question:
            return jsonify({"error": "Field 'question' is required."}), 400
        top_k = int(payload.get("top_k", 3))
        answer = assistant.ask(question, top_k=top_k)
        return jsonify({
            "question": question,
            "results": [
                {
                    "text": result.chunk.text,
                    "source": result.chunk.source,
                    "chunk_id": result.chunk.chunk_id,
                    "page": result.chunk.page,
                    "citation": result.chunk.citation,
                    "similarity_percent": result.similarity_percent,
                }
                for result in answer.results
            ],
        })

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "documents": assistant.document_count,
            "chunks": assistant.chunk_count,
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
