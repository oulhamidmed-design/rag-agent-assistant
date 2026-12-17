from app.ingestion import index_documents, load_directory, split_documents
from app.vectorstore import get_vectorstore
from tests.conftest import DOCS


def test_load_directory_reads_every_document():
    docs = load_directory(DOCS)
    sources = {d.metadata["source"] for d in docs}
    assert {"politique_teletravail.md", "notes_de_frais.md", "conges.md"} <= sources


def test_chunks_respect_size_and_have_stable_ids(settings):
    chunks = split_documents(load_directory(DOCS), settings)
    assert all(len(c.page_content) <= settings.chunk_size for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    again = [c.metadata["chunk_id"] for c in split_documents(load_directory(DOCS), settings)]
    assert ids == again


def test_reindexing_does_not_duplicate_chunks(settings, embeddings):
    store = get_vectorstore(settings, embeddings)
    docs = load_directory(DOCS)
    first = index_documents(docs, store, settings)
    index_documents(docs, store, settings)
    assert len(store.get()["ids"]) == first
