from typing import List, Dict
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    ScoredPoint,
)
from src.core.config import QDRANT_URL, COLLECTION_NAME, EMBEDDING_DIM, SIMILARITY_THRESHOLD
import uuid


client = QdrantClient(url=QDRANT_URL)


def init_collection():
    """Create collection if it doesn't exist."""
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def upsert_chunks(chunks: List[Dict], embeddings: List[List[float]]):
    """Store chunks with their embeddings into Qdrant."""
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"text": chunk["text"], **chunk["metadata"]},
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def search(query_embedding: List[float], top_k: int = 5) -> List[Dict]:
    """Search for nearest chunks. Filter by similarity threshold."""
    results: List[ScoredPoint] = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k,
        score_threshold=SIMILARITY_THRESHOLD,
    )
    return [
        {
            "text": r.payload["text"],
            "source": r.payload.get("source", "unknown"),
            "chunk_index": r.payload.get("chunk_index", 0),
            "score": r.score,
        }
        for r in results
    ]
