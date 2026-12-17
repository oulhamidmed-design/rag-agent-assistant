"""Agentic RAG built with LangGraph.

    START -> rewrite -> retrieve -> grade --(relevant docs)--> generate -> verify -> END
                ^                     |                           ^          |
                |---(no relevant doc, retries left)               |---(not grounded, retries left)
                                      |
                                      +--(no retries left)--> not_found -> END

* rewrite   : turns the question into a search query (a different one on each retry)
* retrieve  : top-k similarity search in the vector store
* grade     : the LLM keeps only the chunks that help answer the question
* generate  : answer with citations, using only the kept chunks
* verify    : the LLM checks that the answer is supported by the chunks
* not_found : honest fallback instead of a made-up answer
"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from app.agent import prompts
from app.agent.state import AgentState


def is_yes(text: str) -> bool:
    return text.strip().lower().lstrip("«\"' ").startswith(("oui", "yes"))


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs)


def build_graph(
    llm: BaseChatModel,
    retriever: BaseRetriever,
    max_retrieval_attempts: int = 2,
    max_generation_attempts: int = 2,
):
    text = StrOutputParser()
    rewrite_chain = prompts.REWRITE | llm | text
    grade_chain = prompts.GRADE | llm | text
    generate_chain = prompts.GENERATE | llm | text
    verify_chain = prompts.VERIFY | llm | text

    def rewrite(state: AgentState) -> AgentState:
        attempts = state.get("retrieval_attempts", 0)
        feedback = ""
        if attempts > 0:
            feedback = (
                f"La requête précédente « {state.get('query', '')} » n'a donné aucun document "
                "pertinent : propose une formulation différente (synonymes, termes plus généraux).\n"
            )
        query = rewrite_chain.invoke({"question": state["question"], "feedback": feedback})
        query = query.strip().strip('"') or state["question"]
        return {"query": query, "retrieval_attempts": attempts + 1, "steps": [f"rewrite: {query}"]}

    def retrieve(state: AgentState) -> AgentState:
        docs = retriever.invoke(state["query"])
        return {"documents": docs, "steps": [f"retrieve: {len(docs)} chunks"]}

    def grade(state: AgentState) -> AgentState:
        kept = [
            doc
            for doc in state["documents"]
            if is_yes(grade_chain.invoke({"question": state["question"], "document": doc.page_content}))
        ]
        return {"documents": kept, "steps": [f"grade: {len(kept)}/{len(state['documents'])} relevant"]}

    def after_grade(state: AgentState) -> str:
        if state["documents"]:
            return "generate"
        if state.get("retrieval_attempts", 0) < max_retrieval_attempts:
            return "rewrite"
        return "not_found"

    def generate(state: AgentState) -> AgentState:
        attempts = state.get("generation_attempts", 0)
        strict = prompts.STRICT_SUFFIX if attempts > 0 else ""
        answer = generate_chain.invoke(
            {"context": format_context(state["documents"]), "question": state["question"], "strict": strict}
        )
        return {"answer": answer.strip(), "generation_attempts": attempts + 1, "steps": ["generate"]}

    def verify(state: AgentState) -> AgentState:
        ok = is_yes(verify_chain.invoke({"context": format_context(state["documents"]), "answer": state["answer"]}))
        return {"grounded": ok, "steps": [f"verify: {'grounded' if ok else 'not grounded'}"]}

    def after_verify(state: AgentState) -> str:
        if state["grounded"] or state.get("generation_attempts", 0) >= max_generation_attempts:
            return END
        return "generate"

    def not_found(state: AgentState) -> AgentState:
        return {"answer": prompts.NOT_FOUND, "grounded": True, "documents": [], "steps": ["not_found"]}

    graph = StateGraph(AgentState)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)
    graph.add_node("not_found", not_found)

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "not_found"])
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, ["generate", END])
    graph.add_edge("not_found", END)
    return graph.compile()
