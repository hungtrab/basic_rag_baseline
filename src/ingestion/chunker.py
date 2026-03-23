from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.core.config import CHUNK_SIZE, CHUNK_OVERLAP
from pathlib import Path


def chunk_text(text: str, source_filename: str) -> List[Dict]:
    """Split text into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {
            "text": chunk,
            "metadata": {
                "source": Path(source_filename).name,
                "chunk_index": i,
            },
        }
        for i, chunk in enumerate(chunks)
    ]
