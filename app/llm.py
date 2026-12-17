"""Factories for the chat model and the embedding model (both served by Ollama)."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings


def get_chat_model(settings: Settings, model: str | None = None) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=model or settings.chat_model,
        temperature=settings.temperature,
    )


def get_embeddings(settings: Settings) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(base_url=settings.ollama_base_url, model=settings.embed_model)
