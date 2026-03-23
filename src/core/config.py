import os
import yaml
from pathlib import Path

CONFIG_DIR = Path(__file__).parent.parent.parent / "config"


def load_yaml(filename: str) -> dict:
    with open(CONFIG_DIR / filename) as f:
        return yaml.safe_load(f)


settings = load_yaml("settings.yaml")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:18081")
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8001")
VLLM_MODEL = os.getenv("VLLM_MODEL", "/models/Qwen2.5-1.5B-Instruct-AWQ")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_docs")

CHUNK_SIZE = settings["ingestion"]["chunk_size"]
CHUNK_OVERLAP = settings["ingestion"]["chunk_overlap"]
EMBEDDING_DIM = settings["ingestion"]["embedding_dim"]
TOP_K = settings["retrieval"]["top_k"]
SIMILARITY_THRESHOLD = settings["retrieval"]["similarity_threshold"]
MAX_TOKENS = settings["generation"]["max_tokens"]
TEMPERATURE = settings["generation"]["temperature"]
