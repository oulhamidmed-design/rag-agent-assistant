"""FastAPI service: chat (JSON or streamed), document ingestion, health check.

uvicorn app.api.main:app --reload
"""

import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.agent import build_graph
from app.api.schemas import ChatRequest, ChatResponse, IngestResponse, Source
from app.config import Settings, get_settings
from app.ingestion import SUPPORTED, index_documents, load_file
from app.vectorstore import get_vectorstore


def to_sources(docs: list[Document]) -> list[Source]:
    seen, sources = set(), []
    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key in seen:
            continue
        seen.add(key)
        page = d.metadata.get("page")
        sources.append(
            Source(
                source=d.metadata.get("source", "?"),
                page=page + 1 if isinstance(page, int) else None,
                excerpt=d.page_content[:240],
            )
        )
    return sources


def create_app(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
) -> FastAPI:
    """Build the app. Tests inject a fake LLM and fake embeddings; production uses Ollama."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from app.llm import get_chat_model, get_embeddings

        chat = llm or get_chat_model(settings)
        emb = embeddings or get_embeddings(settings)
        store = get_vectorstore(settings, emb)
        app.state.store = store
        app.state.graph = build_graph(
            chat,
            store.as_retriever(search_kwargs={"k": settings.top_k}),
            settings.max_retrieval_attempts,
            settings.max_generation_attempts,
        )
        yield

    app = FastAPI(
        title="RAG Agent Assistant",
        description="Assistant interne : répond aux questions des employés à partir des documents de l'entreprise.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": settings.chat_model}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        state = await request.app.state.graph.ainvoke({"question": body.question})
        return ChatResponse(
            answer=state["answer"],
            sources=to_sources(state.get("documents", [])),
            query=state.get("query"),
            grounded=state.get("grounded", False),
            steps=state.get("steps", []),
        )

    @app.post("/chat/stream")
    async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        """Server-Sent Events: `step` events while the agent works, `token` events while it answers,
        then one `done` event with the sources. Only tokens from the generate node are streamed."""
        graph = request.app.state.graph

        async def events() -> AsyncIterator[str]:
            final: dict = {}
            async for mode, chunk in graph.astream({"question": body.question}, stream_mode=["messages", "updates"]):
                if mode == "messages":
                    message, meta = chunk
                    if meta.get("langgraph_node") == "generate" and message.content:
                        yield sse("token", {"text": message.content})
                else:
                    for node, update in chunk.items():
                        final.update(update or {})
                        for step in (update or {}).get("steps", []):
                            yield sse("step", {"node": node, "detail": step})
                        if node == "not_found":
                            yield sse("token", {"text": update["answer"]})
            yield sse(
                "done",
                {
                    "grounded": final.get("grounded", False),
                    "sources": [s.model_dump() for s in to_sources(final.get("documents", []))],
                },
            )

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: Request, files: Annotated[list[UploadFile], File()]) -> IngestResponse:
        docs: list[Document] = []
        with tempfile.TemporaryDirectory() as tmp:
            for upload in files:
                name = Path(upload.filename or "").name
                if Path(name).suffix.lower() not in SUPPORTED:
                    raise HTTPException(415, f"Type de fichier non supporté : {name} (PDF, MD, TXT)")
                path = Path(tmp) / name
                path.write_bytes(await upload.read())
                docs.extend(load_file(path))
        chunks = index_documents(docs, request.app.state.store, settings)
        return IngestResponse(files=len(files), chunks=chunks)

    return app


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


app = create_app()
