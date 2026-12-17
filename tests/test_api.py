from fastapi.testclient import TestClient

from app.api.main import create_app
from tests.conftest import DOCS, scripted_llm


def client_with(settings, embeddings, *responses):
    return TestClient(create_app(settings, scripted_llm(*responses), embeddings))


def test_health(settings, embeddings):
    with client_with(settings, embeddings) as client:
        assert client.get("/health").json()["status"] == "ok"


def test_ingest_then_chat_returns_answer_and_sources(settings, embeddings):
    responses = ["télétravail", "télétravail", "Jusqu'à 2 jours par semaine [politique_teletravail.md]"]
    with client_with(settings, embeddings, *responses) as client:
        files = [("files", ("politique_teletravail.md", (DOCS / "politique_teletravail.md").read_bytes()))]
        ingest = client.post("/ingest", files=files).json()
        assert ingest["files"] == 1 and ingest["chunks"] > 0

        body = client.post("/chat", json={"question": "Combien de jours de télétravail ?"}).json()
        assert body["answer"].startswith("Jusqu'à 2 jours") and body["grounded"]
        assert body["sources"] and body["sources"][0]["source"] == "politique_teletravail.md"


def test_ingest_rejects_unsupported_files(settings, embeddings):
    with client_with(settings, embeddings) as client:
        response = client.post("/ingest", files=[("files", ("virus.exe", b"MZ"))])
        assert response.status_code == 415


def test_chat_validates_input(settings, embeddings):
    with client_with(settings, embeddings) as client:
        assert client.post("/chat", json={"question": ""}).status_code == 422


def test_stream_emits_steps_tokens_and_done(settings, embeddings):
    responses = ["télétravail", "télétravail", "Deux jours par semaine."]
    with client_with(settings, embeddings, *responses) as client:
        files = [("files", ("politique_teletravail.md", (DOCS / "politique_teletravail.md").read_bytes()))]
        client.post("/ingest", files=files)
        text = client.post("/chat/stream", json={"question": "Télétravail ?"}).text
    assert "event: step" in text and "event: token" in text and "event: done" in text
