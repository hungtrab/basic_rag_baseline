from pydantic import BaseModel
from typing import List, Optional


class IngestRequest(BaseModel):
    file_path: str


class IngestResponse(BaseModel):
    status: str
    chunks_stored: int
    source: str


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    query: str
    contexts: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    services: dict
