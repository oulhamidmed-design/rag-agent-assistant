from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.agent import build_graph
from app.agent.graph import is_yes
from app.agent.grounding import contains_expected, is_grounded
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
        "peut télétravailler jusqu'à 2 jours par semaine",  # grade TELETRAVAIL: copies a sentence
        "AUCUNE",  # grade FRAIS
        "Jusqu'à 2 jours par semaine [politique_teletravail.md].",  # generate
    )
    retriever = ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])
    state = build_graph(llm, retriever).invoke({"question": "Combien de jours de télétravail ?"})

    assert state["documents"] == [TELETRAVAIL]
    assert "2 jours" in state["answer"] and state["grounded"]
    assert retriever.queries == ["Combien de jours de télétravail ?"]  # 1st pass: the question itself
    assert [s.split(":")[0] for s in state["steps"]] == ["rewrite", "retrieve", "grade", "generate", "verify"]


def test_rewrites_the_query_when_nothing_is_relevant():
    llm = scripted_llm(
        "AUCUNE",
        "AUCUNE",  # first attempt (raw question): nothing relevant
        '"télétravail" ou "travail à distance"',  # rewrite, in the messy style of small models
        "jusqu'à 2 jours par semaine",
        "AUCUNE",  # second attempt: one relevant chunk
        "Le télétravail est possible 2 jours par semaine [politique_teletravail.md]",
    )
    retriever = ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])
    state = build_graph(llm, retriever).invoke({"question": "télétravail ?"})

    assert retriever.queries == ["télétravail ?", "télétravail travail à distance"]
    assert state["retrieval_attempts"] == 2 and state["grounded"]


def test_returns_honest_fallback_when_documents_never_match():
    llm = scripted_llm("AUCUNE", "AUCUNE", "q2", "AUCUNE", "Le cours est de 42 €.")  # invented quote
    state = build_graph(llm, ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])).invoke(
        {"question": "Quel est le cours de l'action ?"}
    )
    assert state["answer"] == NOT_FOUND
    assert state["steps"][-1] == "not_found"


def test_regenerates_when_answer_is_not_grounded():
    llm = scripted_llm(
        "jusqu'à 2 jours par semaine",
        "AUCUNE",
        "3 jours par semaine",  # hallucinated figure: verify rejects it
        "2 jours par semaine [politique_teletravail.md]",  # stricter regeneration
    )
    state = build_graph(llm, ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])).invoke({"question": "télétravail ?"})
    assert state["generation_attempts"] == 2
    assert state["answer"].startswith("2 jours") and state["grounded"]


def test_grounding_rejects_wrong_figures_and_unrelated_claims():
    ctx = "Chaque salarié peut télétravailler jusqu'à 2 jours par semaine. Indemnité : 2,50 € par jour."
    assert is_grounded("Jusqu'à 2 jours par semaine [politique_teletravail.md].", ctx)
    assert is_grounded("L'indemnité est de 2.50 € par jour.", ctx)
    assert not is_grounded("Vous pouvez télétravailler 4 jours par semaine.", ctx)
    assert not is_grounded("2 mois par semaine.", ctx)
    assert is_grounded(
        "La longueur minimale d'un mot de passe est de **14 caractères**.",
        "Les mots de passe font au moins 14 caractères.",
    )
    assert not is_grounded("Le télétravail est interdit le vendredi et le lundi.", ctx)


def test_expected_fact_matching_for_the_evaluation():
    assert contains_expected("Vous avez droit à 25 jours ouvrés de congés.", "25 jours ouvrés")
    assert contains_expected("Il faut appeler le poste 4400.", "poste 4400")
    assert contains_expected("L'entreprise prend en charge 60% de la mutuelle.", "60 %")
    assert contains_expected("C'est le mardi.", "le mardi")
    assert not contains_expected("Vous avez droit à 30 jours.", "25 jours ouvrés")


def test_generator_refusal_becomes_the_standard_message():
    llm = scripted_llm(
        "jusqu'à 2 jours par semaine",
        "AUCUNE",
        "Selon les extraits, je n'ai pas trouvé d'informations sur la mutuelle.",
    )
    state = build_graph(llm, ListRetriever(docs=[TELETRAVAIL, FRAIS], queries=[])).invoke({"question": "Mutuelle ?"})
    assert state["answer"] == NOT_FOUND and state["steps"][-1] == "verify: refusal"
