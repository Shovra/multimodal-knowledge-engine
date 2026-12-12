from typing import Literal

from pydantic import BaseModel, Field

QueryCategory = Literal[
    "single_hop",
    "table_reasoning",
    "multi_hop",
    "unanswerable",
]


class EvalExample(BaseModel):
    query_id: str
    category: QueryCategory
    question: str
    expected_answer: str | None = None
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_pages: list[int] = Field(default_factory=list)
    must_refuse: bool = False
