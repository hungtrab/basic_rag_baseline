"""
RAGAS evaluation module.
Called by scripts/evaluate.py or directly.
"""
from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy


def run_ragas(samples: List[Dict]) -> Dict[str, float]:
    """
    Run RAGAS evaluation on a list of samples.
    Each sample must have: question, answer, contexts (list[str]), ground_truth.
    Returns dict with faithfulness and answer_relevancy scores.
    """
    ds = Dataset.from_dict({
        "question": [s["question"] for s in samples],
        "answer": [s["answer"] for s in samples],
        "contexts": [s["contexts"] for s in samples],
        "ground_truth": [s["ground_truth"] for s in samples],
    })
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    return {
        "faithfulness": result["faithfulness"],
        "answer_relevancy": result["answer_relevancy"],
    }
