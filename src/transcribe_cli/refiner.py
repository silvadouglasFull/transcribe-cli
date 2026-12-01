# src/transcribe_cli/refiner.py
"""Post-processing of raw pt-BR transcripts using a local Ollama model."""

import asyncio
import json
import httpx
from pydantic import ValidationError
from transcribe_cli.models import RefinedTranscript

SYSTEM_PROMPT = """You are a technical transcript editor for Brazilian Portuguese (pt-BR).
You will receive a raw speech-to-text transcript generated from audio that may contain noise.
Your task:
1. Fix punctuation, accentuation, spelling, and grammatical agreement in pt-BR.
2. Adjust words clearly truncated or distorted by noise only when the context is unambiguous.
3. NEVER invent facts, summarize sections, alter meaning, or add words that were not spoken.
4. Keep paragraphs clean and faithful to the original audio.
5. Return ONLY a JSON object with exact keys: "corrected_text" (string in pt-BR) and "uncertain_segments_count" (integer)."""


def _build_chat_endpoint(base_url: str) -> str:
    """Resolve /api/chat whether pointing directly to Ollama or via /ollama/ proxy."""
    normalized = base_url.rstrip("/")
    return f"{normalized}/api/chat"


def _parse_refined_response(content: str, fallback_text: str) -> RefinedTranscript:
    """Parse structured JSON from Ollama with safe fallback to raw transcript."""
    try:
        return RefinedTranscript.model_validate_json(content)
    except ValidationError:
        data = json.loads(content)
        if isinstance(data, dict):
            for key in ("corrected_text", "text", "transcript", "revised_text"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return RefinedTranscript(
                        corrected_text=value.strip(),
                        uncertain_segments_count=1,
                    )
        return RefinedTranscript(
            corrected_text=fallback_text,
            uncertain_segments_count=1,
        )


async def refine_transcript_with_ollama(
    raw_text: str,
    ollama_url: str,
    model: str,
    timeout_seconds: float = 180.0,
    max_retries: int = 2,
) -> RefinedTranscript:
    """Send raw transcript to Ollama with structured output schema and retries."""
    if not raw_text.strip():
        return RefinedTranscript(corrected_text="", uncertain_segments_count=0)

    endpoint = _build_chat_endpoint(ollama_url)
    payload = {
        "model": model,
        "stream": False,
        "format": RefinedTranscript.model_json_schema(),
        "options": {
            "temperature": 0.1,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Return a JSON object with 'corrected_text' and 'uncertain_segments_count'. "
                    f"Revise the pt-BR transcript below:\n\n{raw_text}"
                ),
            },
        ],
    }

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(endpoint, json=payload)
                response.raise_for_status()
                body = response.json()
                content = body["message"]["content"]
                return _parse_refined_response(content, fallback_text=raw_text)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                await asyncio.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Ollama refinement failed after retries: {last_error}") from last_error