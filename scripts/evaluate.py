"""
CLI script to run RAGAS evaluation.
Usage: python scripts/evaluate.py --dataset eval/dataset.json
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.embedder import embed_query
from src.retrieval.vector_store import search
from src.generation.prompt_builder import build_messages
from src.generation.llm_client import generate


async def run_query(question: str):
    q_emb = await embed_query(question)
    contexts = search(q_emb, top_k=5)
    if not contexts:
        return "Tôi không tìm thấy thông tin này trong tài liệu.", [], contexts
    messages = build_messages(question, contexts)
    answer, sources = await generate(messages)
    return answer, sources, contexts


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/dataset.json")
    parser.add_argument("--output-dir", default="eval/results")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        sys.exit(1)

    with open(dataset_path) as f:
        dataset = json.load(f)

    print(f"Running evaluation on {len(dataset)} questions...\n")

    results = []
    for i, item in enumerate(dataset):
        question = item["question"]
        ground_truth = item["ground_truth"]
        print(f"[{i+1}/{len(dataset)}] {question[:60]}...")

        answer, sources, contexts = await run_query(question)
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "answer": answer,
            "sources": sources,
            "contexts": [c["text"] for c in contexts],
        })

    # Run RAGAS
    print("\nRunning RAGAS metrics...")
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness
        from ragas.llms import LangchainLLMWrapper
        from langchain_openai import ChatOpenAI
        from datasets import Dataset
        import os

        vllm_url = os.getenv("VLLM_URL", "http://vllm:8000")
        vllm_model = os.getenv("VLLM_MODEL", "/models/Qwen2.5-1.5B-Instruct-AWQ")
        embedding_url = os.getenv("EMBEDDING_URL", "http://jina-embedding:18081")

        judge_llm = LangchainLLMWrapper(ChatOpenAI(
            base_url=f"{vllm_url}/v1",
            api_key="not-needed",
            model=vllm_model,
            temperature=0,
            max_tokens=512,
        ))
        # Infinity v0.0.77 uses /embeddings not /v1/embeddings
        # Use only faithfulness (no embedding needed) to avoid 404
        faithfulness.llm = judge_llm

        # Truncate contexts to avoid context length overflow in RAGAS judge prompts
        ragas_data = {
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [[c[:400] for c in r["contexts"][:3]] for r in results],
            "ground_truth": [r["ground_truth"] for r in results],
        }
        ds = Dataset.from_dict(ragas_data)
        score = evaluate(ds, metrics=[faithfulness])

        def safe_score(val):
            """Handle list or float, return mean ignoring None/NaN."""
            import math
            if isinstance(val, list):
                valid = [v for v in val if v is not None and not (isinstance(v, float) and math.isnan(v))]
                return sum(valid) / len(valid) if valid else float("nan")
            return val if val is not None else float("nan")

        faith_score = safe_score(score["faithfulness"])

        print(f"\n=== RAGAS Results ===")
        print(f"Faithfulness:     {faith_score:.4f}" if not (isinstance(faith_score, float) and __import__('math').isnan(faith_score)) else "Faithfulness:     N/A (all failed)")

        output = {
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(dataset),
            "ragas_scores": {
                "faithfulness": faith_score if not __import__('math').isnan(faith_score) else None,
            },
            "details": results,
        }
    except ImportError:
        print("RAGAS not installed. Saving raw results only.")
        output = {"timestamp": datetime.now().isoformat(), "details": results}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
