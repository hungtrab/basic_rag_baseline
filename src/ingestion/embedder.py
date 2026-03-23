from typing import List
import httpx
from src.core.config import EMBEDDING_URL, EMBEDDING_DIM


async def embed_texts(texts: List[str]) -> List[List[float]]:
    """Call Infinity Server (Jina v3) to get embeddings."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{EMBEDDING_URL}/embeddings",
            json={"input": texts, "model": "BAAI/bge-m3"},
        )
        response.raise_for_status()
        data = response.json()
        # Sort by index to maintain order
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in embeddings]


async def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    results = await embed_texts([query])
    return results[0]
