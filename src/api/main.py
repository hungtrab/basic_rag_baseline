from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.api.routes import router
from src.retrieval.vector_store import init_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_collection()
    yield


app = FastAPI(
    title="RAG Pipeline API",
    description="Baseline RAG system: Jina v3 + Qdrant + Ollama",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
