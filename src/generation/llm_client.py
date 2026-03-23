import json
from typing import List, Dict, Tuple
import httpx
from openai import AsyncOpenAI
from src.core.config import VLLM_URL, VLLM_MODEL, MAX_TOKENS, TEMPERATURE


def make_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=f"{VLLM_URL}/v1",
        api_key="not-needed",
        http_client=httpx.AsyncClient(timeout=60.0),
    )


async def generate(messages: List[Dict]) -> Tuple[str, List[str]]:
    """Call vLLM OpenAI-compatible API and parse JSON response."""
    client = make_client()
    response = await client.chat.completions.create(
        model=VLLM_MODEL,
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    raw = response.choices[0].message.content

    try:
        parsed = json.loads(raw)
        answer = parsed.get("answer", raw)
        sources = parsed.get("sources", [])
    except json.JSONDecodeError:
        answer = raw
        sources = []

    return answer, sources
