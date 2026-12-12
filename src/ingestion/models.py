from pydantic import BaseModel, Field


class ExtractedTable(BaseModel):
    table_id: str
    page_numbers: list[int]
    markdown: str
    num_rows: int
    num_cols: int


class ParsedDocument(BaseModel):
    doc_id: str
    filename: str
    sha256: str
    num_pages: int
    markdown: str
    tables: list[ExtractedTable] = Field(default_factory=list)
