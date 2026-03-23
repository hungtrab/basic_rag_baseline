from typing import List, Dict
from pathlib import Path
import yaml

PROMPTS_PATH = Path(__file__).parent.parent.parent / "config" / "prompts.yaml"

_prompts = None


def _load_prompts() -> dict:
    global _prompts
    if _prompts is None:
        with open(PROMPTS_PATH) as f:
            _prompts = yaml.safe_load(f)
    return _prompts


def build_messages(query: str, contexts: List[Dict]) -> List[Dict]:
    """Build chat messages from query and retrieved contexts."""
    prompts = _load_prompts()

    context_text = "\n\n".join(
        f"[{i+1}] (Nguồn: {c['source']}, chunk {c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(contexts)
    )

    user_content = prompts["user"].format(context=context_text, query=query)

    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": user_content},
    ]
