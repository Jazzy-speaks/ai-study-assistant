"""Tests for TF-IDF retrieval and the StudyAssistant engine."""

from assistant import StudyAssistant
from assistant.chunker import chunk_text
from assistant.retriever import TfidfRetriever


def make_assistant() -> StudyAssistant:
    assistant = StudyAssistant(chunk_size=300, overlap=50)
    assistant.add_text(
        "Overfitting is when a model memorises training data and performs "
        "poorly on unseen data. Regularisation helps reduce overfitting.",
        source="ml.txt",
    )
    assistant.add_text(
        "Photosynthesis is how plants convert sunlight, water and carbon "
        "dioxide into oxygen and glucose.",
        source="biology.txt",
    )
    assistant.add_text(
        "A neural network is made of layers of neurons. Backpropagation "
        "adjusts the weights during training using gradient descent.",
        source="dl.txt",
    )
    return assistant


def test_relevant_document_ranks_first():
    answer = make_assistant().ask("What is overfitting and how to reduce it?")
    assert answer.found
    assert answer.results[0].chunk.source == "ml.txt"
    assert answer.results[0].score > 0


def test_neural_network_question_finds_dl_notes():
    answer = make_assistant().ask("How does backpropagation train a neural network?")
    assert answer.results[0].chunk.source == "dl.txt"


def test_unrelated_question_returns_no_results():
    answer = make_assistant().ask("What is the capital city of France?")
    assert answer.results == []


def test_top_k_limits_results_and_scores_are_sorted():
    assistant = make_assistant()
    answer = assistant.ask("model training data network", top_k=2)
    assert len(answer.results) <= 2
    scores = [r.score for r in answer.results]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1 for s in scores)


def test_retriever_with_no_chunks_returns_empty():
    assert TfidfRetriever([]).search("anything") == []


def test_loading_text_file_from_disk(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("# Search\n\nTF-IDF ranks documents by word importance "
                     "and cosine similarity compares the vectors.",
                     encoding="utf-8")
    assistant = StudyAssistant()
    added = assistant.add_document(notes)
    assert added >= 1
    answer = assistant.ask("How does TF-IDF rank documents?")
    assert answer.results[0].chunk.source == "notes.md"


def test_chunk_text_used_directly_by_retriever():
    chunks = chunk_text("Gradient descent minimises the loss function.",
                        source="opt.txt")
    results = TfidfRetriever(chunks).search("gradient descent loss")
    assert len(results) == 1
    assert results[0].similarity_percent > 0
