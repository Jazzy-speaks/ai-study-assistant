"""Tests for the Flask web UI using Flask's test_client (no real server)."""

import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text(
        "Overfitting means a model memorises training data and fails on "
        "unseen data. More data and regularisation reduce overfitting.",
        encoding="utf-8",
    )
    app = create_app(docs_dir=tmp_path)
    app.config["TESTING"] = True
    return app.test_client()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["documents"] == 1
    assert data["chunks"] >= 1


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"AI Study Assistant" in response.data


def test_api_ask_returns_cited_passage(client):
    response = client.post("/api/ask", json={"question": "What is overfitting?"})
    assert response.status_code == 200
    results = response.get_json()["results"]
    assert results
    assert results[0]["source"] == "notes.txt"
    assert "overfitting" in results[0]["text"].lower()
    assert results[0]["similarity_percent"] > 0


def test_api_ask_requires_question(client):
    response = client.post("/api/ask", json={})
    assert response.status_code == 400
