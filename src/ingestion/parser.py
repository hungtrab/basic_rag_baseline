import pymupdf4llm
from pathlib import Path


def parse_pdf(file_path: str) -> str:
    """Parse PDF file to markdown text using pymupdf4llm."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files supported, got: {path.suffix}")

    md_text = pymupdf4llm.to_markdown(str(path))
    return md_text
