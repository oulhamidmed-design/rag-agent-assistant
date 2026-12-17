"""Chroma vector store: embedded (local folder) for dev, client/server on Kubernetes."""

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import Settings


def get_vectorstore(settings: Settings, embeddings: Embeddings) -> Chroma:
    if settings.chroma_host:
        import chromadb

        client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        return Chroma(
            client=client,
            collection_name=settings.collection,
            embedding_function=embeddings,
        )
    return Chroma(
        collection_name=settings.collection,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )
