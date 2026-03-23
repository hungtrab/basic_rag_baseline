from fastapi import APIRouter, HTTPException
import httpx

from src.core.models import IngestRequest, IngestResponse, QueryRequest, QueryResponse, HealthResponse
from src.core.config import QDRANT_URL, EMBEDDING_URL, VLLM_URL
from src.ingestion.parser import parse_pdf
from src.ingestion.chunker import chunk_text
from src.ingestion.embedder import embed_texts, embed_query
from src.retrieval.vector_store import upsert_chunks, search
from src.generation.prompt_builder import build_messages
from src.generation.llm_client import generate

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    services = {}
    checks = {
        "qdrant": f"{QDRANT_URL}/readyz",
        "embedding": f"{EMBEDDING_URL}/health",
        "vllm": f"{VLLM_URL}/health",
    }
    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, url in checks.items():
            try:
                r = await client.get(url)
                services[name] = "ok" if r.status_code == 200 else "error"
            except Exception:
                services[name] = "unreachable"

    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return HealthResponse(status=overall, services=services)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest):
    try:
        text = parse_pdf(req.file_path)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    chunks = chunk_text(text, req.file_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks extracted from document")

    texts = [c["text"] for c in chunks]
    embeddings = await embed_texts(texts)
    stored = upsert_chunks(chunks, embeddings)

    return IngestResponse(
        status="success",
        chunks_stored=stored,
        source=req.file_path,
    )


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    query_embedding = await embed_query(req.query)
    contexts = search(query_embedding, top_k=req.top_k)

    if not contexts:
        return QueryResponse(
            answer="Tôi không tìm thấy thông tin này trong tài liệu.",
            sources=[],
            query=req.query,
        )

    messages = build_messages(req.query, contexts)
    answer, sources = await generate(messages)

    if not sources:
        sources = [f"{c['source']}:{c['chunk_index']}" for c in contexts]

    return QueryResponse(
        answer=answer,
        sources=sources,
        query=req.query,
        contexts=[c["text"] for c in contexts],
    )
