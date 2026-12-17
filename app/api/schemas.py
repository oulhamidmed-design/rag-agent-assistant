from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["Combien de jours de télétravail par semaine ?"])


class Source(BaseModel):
    source: str
    page: int | None = None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    query: str | None = None
    grounded: bool
    steps: list[str]


class IngestResponse(BaseModel):
    files: int
    chunks: int
