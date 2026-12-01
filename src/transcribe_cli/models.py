# src/transcribe_cli/models.py
"""Data models for audio transcription and Ollama post-processing."""

from pydantic import BaseModel, Field


class RefinedTranscript(BaseModel):
    """Structured output returned by Ollama after reviewing raw ASR text."""

    corrected_text: str = Field(
        description=(
            "Portuguese (pt-BR) transcript with fixed punctuation, casing, "
            "and obvious phonetic/noisy ASR typos without adding or inventing facts."
        )
    )
    uncertain_segments_count: int = Field(
        default=0,
        ge=0,
        description="Number of noisy or ambiguous passages left cautiously.",
    )