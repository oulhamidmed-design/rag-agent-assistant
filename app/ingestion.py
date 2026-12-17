"""Document ingestion: load -> split -> embed -> store.

Run it from the command line to index the sample documents:

    python -m app.ingestion            # indexes settings.docs_dir
    python -m app.ingestion path/to/docs
"""

import hashlib
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings

SUPPORTED = {".pdf", ".md", ".txt"}


def load_file(path: Path) -> list[Document]:
    """Load one file into LangChain documents (one per PDF page, one per text file)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return [
            Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": i})
            for i, page in enumerate(PdfReader(path).pages)
        ]
    if suffix in {".md", ".txt"}:
        return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})]
    raise ValueError(f"Unsupported file type: {path.name}")


def load_directory(directory: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path))
    return docs


def split_documents(docs: list[Document], settings: Settings) -> list[Document]:
    """Split on paragraphs first, then sentences, so chunks stay readable."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["chunk_id"] = chunk_id(chunk)
    return chunks


def chunk_id(chunk: Document) -> str:
    """Stable id: re-ingesting the same file updates chunks instead of duplicating them."""
    key = f"{chunk.metadata.get('source')}|{chunk.metadata.get('page', 0)}|{chunk.metadata.get('start_index', 0)}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def index_documents(docs: list[Document], store: VectorStore, settings: Settings) -> int:
    chunks = split_documents(docs, settings)
    if chunks:
        store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return len(chunks)


def main() -> None:
    from app.llm import get_embeddings
    from app.vectorstore import get_vectorstore

    settings = get_settings()
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else settings.docs_dir)
    docs = load_directory(directory)
    store = get_vectorstore(settings, get_embeddings(settings))
    count = index_documents(docs, store, settings)
    print(f"Indexed {len(docs)} documents as {count} chunks from {directory}")


if __name__ == "__main__":
    main()
