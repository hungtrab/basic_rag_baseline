"""
CLI script to ingest PDF documents into the RAG pipeline.
Usage: python scripts/ingest.py --data-dir ./data
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.parser import parse_pdf
from src.ingestion.chunker import chunk_text
from src.ingestion.embedder import embed_texts
from src.retrieval.vector_store import init_collection, upsert_chunks


async def ingest_file(file_path: Path):
    print(f"[+] Parsing: {file_path.name}")
    text = parse_pdf(str(file_path))

    print(f"    Chunking...")
    chunks = chunk_text(text, str(file_path))
    print(f"    {len(chunks)} chunks created")

    print(f"    Embedding...")
    texts = [c["text"] for c in chunks]
    embeddings = await embed_texts(texts)

    print(f"    Storing in Qdrant...")
    stored = upsert_chunks(chunks, embeddings)
    print(f"    Done: {stored} vectors stored\n")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data", help="Directory with PDF files")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    pdfs = list(data_dir.glob("*.pdf"))

    if not pdfs:
        print(f"No PDF files found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(pdfs)} PDF(s) to ingest\n")
    init_collection()

    for pdf in pdfs:
        await ingest_file(pdf)

    print("All documents ingested successfully.")


if __name__ == "__main__":
    asyncio.run(main())
