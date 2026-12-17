"""Application settings, read from environment variables (or a .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM served by Ollama (local, nothing leaves the company network)
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"
    temperature: float = 0.1

    # Vector store: local persisted Chroma, or a Chroma server when chroma_host is set
    chroma_dir: str = "./.chroma"
    chroma_host: str | None = None
    chroma_port: int = 8000
    collection: str = "internal_docs"

    # Chunking and retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4

    # Agent: how many times it may rewrite the query / regenerate the answer
    max_retrieval_attempts: int = 2
    max_generation_attempts: int = 2

    # Ingestion folder used by `python -m app.ingestion`
    docs_dir: str = "./data/docs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
