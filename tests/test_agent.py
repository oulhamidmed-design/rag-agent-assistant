from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.agent import build_graph
from app.agent.graph import is_yes
from app.agent.prompts import NOT_FOUND
from tests.conftest import scripted_llm


class ListRetriever(BaseRetriever):
    """Returns a fixed list of documents and records the queries it receives."""

    docs: list[Document]
    queries: list[str] = []

    def _get_relevant_documents(self, query, *, run_manager=None):
        self.queries.append(query)
        return self.docs


TELETRAVAIL = Document(
    page_content="Chaque salarié éligible peut télétravailler jusqu'à 2 jours par semaine.",
    metadata={"source": "politique_teletravail.md"},
)
FRAIS = Document(page_content="Repas d'affaires : 25 € à Paris.", metadata={"source": "notes_de_frais.md"})


def test_is_yes_handles_french_and_english():
    assert is_yes("Oui.") and is_yes(" « oui »") and is_yes("Yes")
    assert not is_yes("non") and not is_yes("No")


def test_happy_path_keeps_relevant_chunks_and_answers():
    llm = scripted_llm(
        "télétravail nombre de jours par semaine",  # rewrite
        "oui",  # grade TELETRAVAIL
        "non",  # grade FRAIS
        "Jusqu'à 2 jours par semaine [politique_teletravail.md].",  # generate
        "oui",  # verify
    )
    retriever = ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])
    state = build_graph(llm, retriever).invoke({"question": "Combien de jours de télétravail ?"})

    assert state["documents"] == [TELETRAVAIL]
    assert "2 jours" in state["answer"] and state["grounded"]
    assert retriever.queries == ["télétravail nombre de jours par semaine"]
    assert [s.split(":")[0] for s in state["steps"]] == ["rewrite", "retrieve", "grade", "generate", "verify"]


def test_rewrites_the_query_when_nothing_is_relevant():
    llm = scripted_llm(
        "requête 1",
        "non",
        "non",  # first attempt: nothing relevant
        "requête 2",
        "oui",
        "non",  # second attempt: one relevant chunk
        "Réponse [politique_teletravail.md]",
        "oui",
    )
    retriever = ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])
    state = build_graph(llm, retriever).invoke({"question": "télétravail ?"})

    assert retriever.queries == ["requête 1", "requête 2"]
    assert state["retrieval_attempts"] == 2 and state["grounded"]


def test_returns_honest_fallback_when_documents_never_match():
    llm = scripted_llm("q1", "non", "non", "q2", "non", "non")
    state = build_graph(llm, ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])).invoke(
        {"question": "Quel est le cours de l'action ?"}
    )
    assert state["answer"] == NOT_FOUND
    assert state["steps"][-1] == "not_found"


def test_regenerates_when_answer_is_not_grounded():
    llm = scripted_llm(
        "q",
        "oui",
        "non",
        "3 jours par semaine",  # hallucinated answer
        "non",  # verify rejects it
        "2 jours par semaine [politique_teletravail.md]",  # stricter regeneration
        "oui",
    )
    state = build_graph(llm, ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])).invoke({"question": "télétravail ?"})
    assert state["generation_attempts"] == 2
    assert state["answer"].startswith("2 jours") and state["grounded"]
