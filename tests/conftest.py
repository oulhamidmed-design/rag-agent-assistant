"""Test fixtures: a scripted fake LLM and deterministic fake embeddings, so tests run
without Ollama (in CI, on any laptop)."""

from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(chroma_dir=str(tmp_path / "chroma"), collection="test", top_k=2, docs_dir=str(DOCS))


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


def scripted_llm(*responses: str) -> FakeListChatModel:
    """A fake chat model that returns the given answers in order (one per LLM call)."""
    return FakeListChatModel(responses=list(responses))
