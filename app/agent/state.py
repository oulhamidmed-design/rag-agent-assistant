"""State shared by the nodes of the LangGraph agent."""

from operator import add
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict, total=False):
    question: str  # the employee's original question
    query: str  # the search query produced by the rewrite node
    documents: list[Document]  # chunks kept after relevance grading
    answer: str
    grounded: bool  # did the verification node accept the answer?
    retrieval_attempts: int
    generation_attempts: int
    steps: Annotated[list[str], add]  # execution trace, appended by every node
