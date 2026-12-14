# AI Study Assistant

A document question-answering assistant for students: load your study notes
(`.txt`, `.md`, `.pdf`), ask a question in plain English, and get back the
most relevant passages from your own documents — each with a source citation
(file name, chunk, and page number for PDFs) and a similarity score.

It is a **RAG-lite** system: retrieval works like the "R" in
Retrieval-Augmented Generation, but there is **no LLM and no API key**.
Answers are passages quoted directly from your documents, ranked with
TF-IDF + cosine similarity (scikit-learn), so everything runs locally and
free. The similarity percentage is a TF-IDF cosine score — it shows how
closely a passage matches your question's wording, not a probability that
an answer is correct.

**Author:** M. Talha Tariq — BSCS student, AI/ML + full-stack development.

## Features

- Load `.txt`, `.md` and `.pdf` documents (PDF text extracted page by page
  with `pypdf`, so citations include page numbers)
- Overlapping text chunking, so context is not lost at chunk boundaries
- TF-IDF vectorisation (unigrams + bigrams, English stop-words removed)
- Cosine-similarity ranking of passages for each question
- Source citations and similarity scores on every result
- **CLI**: ask one question via argument, or chat interactively
- **Flask web UI**: search page plus a small JSON API (`/api/ask`, `/health`)
- Sample AI/ML study notes included, so the demo works out of the box
- Unit tests for chunking, retrieval and the web app (pytest)

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Retrieval / ML | scikit-learn (TF-IDF, cosine similarity) |
| PDF parsing | pypdf |
| Web UI | Flask + HTML/CSS (no JS framework) |
| Tests | pytest (incl. Flask `test_client`) |

## How It Works / Architecture

```text
Documents (.txt / .md / .pdf)
        |
        v
  loader.py      read files; PDFs page by page
        |
        v
  chunker.py     split into ~600-character chunks with 120-char overlap
        |
        v
  retriever.py   TF-IDF vectors (1-2 word phrases) for every chunk
        |
        v
  engine.py      StudyAssistant.ask(): vectorise the question,
                 cosine-similarity rank all chunks, return top-k
        |
   +----+----+
   v         v
 cli.py    app.py (Flask web UI + JSON API)
```

1. **Chunking** — each document is split into overlapping passages. Overlap
   means a sentence near a boundary still appears with its context in the
   neighbouring chunk.
2. **Indexing** — every chunk becomes a TF-IDF vector. Words that are rare
   across your notes (e.g. "overfitting") weigh more than common words.
3. **Retrieval** — your question is vectorised the same way and compared
   with every chunk using cosine similarity. The top passages are returned
   with citations, best match first. If nothing matches, the assistant says
   so instead of inventing an answer.

## Setup (Windows, VS Code terminal)

Open the project folder in VS Code, then in the integrated terminal
(Terminal → New Terminal):

```powershell
# 1. Create and activate a virtual environment
py -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

> If PowerShell blocks activation with an execution-policy error, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that
> terminal, then activate again.

macOS/Linux equivalent: `python3 -m venv venv`, then
`source venv/bin/activate`, then the same `pip install` command.

## Usage

### Command line

```powershell
# Ask one question against the included sample notes
python cli.py --question "What is overfitting and how can it be reduced?"

# Interactive mode (type questions, 'quit' to exit)
python cli.py

# Ask over your own files / folders (mix .txt, .md, .pdf)
python cli.py --docs sample_notes "D:\Notes\lecture1.pdf" --question "What is a neural network?" --top-k 5
```

Example output (passage trimmed here for readability):

```text
Loaded ...\sample_notes (13 chunks)
Ready: 2 document(s), 13 chunks indexed.

Top 2 matching passage(s) for: What is overfitting and how can it be reduced?

[1] Similarity: 24.7%  |  Source: machine_learning_basics.txt, chunk 1
... What is Overfitting? Overfitting happens when a model memorises the
training data, including its noise, instead of learning the general
pattern. An overfitted model scores very well on training data but poorly
on new, unseen data. Common defences against overfitting are collecting
more data, using a simpler model, applying regularisation, ...

Note: passages are quoted from your documents; similarity is a TF-IDF
cosine score, not a correctness probability.
```

### Web UI

```powershell
python app.py
```

Then open <http://127.0.0.1:5000> in your browser and ask questions there.
The web app loads everything in `sample_notes/` at startup — drop your own
`.txt`/`.md`/`.pdf` files into that folder and restart to search them.

JSON API:

```powershell
curl -X POST http://127.0.0.1:5000/api/ask -H "Content-Type: application/json" -d "{\"question\": \"What is TF-IDF?\", \"top_k\": 3}"
```

### Tests

```powershell
python -m pytest -q
```

## Project Structure

```text
ai-study-assistant/
├── assistant/
│   ├── __init__.py     # package exports
│   ├── chunker.py      # overlapping text chunking + Chunk dataclass
│   ├── loader.py       # .txt/.md/.pdf loading (PDF pages -> citations)
│   ├── retriever.py    # TF-IDF index + cosine-similarity search
│   └── engine.py       # StudyAssistant facade + answer formatting
├── sample_notes/       # sample AI/ML notes so the demo runs immediately
│   ├── ai_fundamentals.md
│   └── machine_learning_basics.txt
├── templates/
│   └── index.html      # Flask search page
├── static/
│   └── style.css
├── tests/
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_app.py
├── app.py              # Flask web UI + JSON API
├── cli.py              # command-line interface
├── requirements.txt
└── README.md
```

## Limitations (honest ones)

- Retrieval is keyword-based: a question phrased with very different words
  (synonyms) from the notes may miss the right passage. Semantic embeddings
  would fix this — see Future Improvements.
- Answers are quoted passages, not generated explanations. That keeps them
  grounded in your notes, but you still read and summarise them yourself.
- Scanned/image-only PDFs have no extractable text; OCR is not included.
- The index is rebuilt in memory on startup — fine for course notes, not
  designed for a huge document library.

## Future Improvements

- Semantic search with sentence embeddings (e.g. sentence-transformers) and
  a vector index, keeping TF-IDF as a hybrid keyword signal
- Optional LLM layer that writes a short answer grounded in the retrieved
  passages, with the same citations
- File-upload page in the web UI and per-user document collections
- OCR for scanned PDFs, and support for `.docx`/`.pptx` lecture slides
- A small labelled question set to measure retrieval quality (Recall@k)
  before/after each improvement
- Highlighting matched keywords inside returned passages
