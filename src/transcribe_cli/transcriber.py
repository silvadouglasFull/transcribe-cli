# src/transcribe_cli/transcriber.py
"""Speech-to-text transcription in Brazilian Portuguese using Faster-Whisper."""

import asyncio
from pathlib import Path
from faster_whisper import WhisperModel


def output_exists_in_data(output_path: Path, data_dir: Path = Path("/data")) -> bool:
    """Return True if a file with output_path's filename exists inside data_dir."""
    candidate = data_dir / output_path.name
    return candidate.is_file()


def _transcribe_wav_sync(
    wav_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    initial_prompt: str,
) -> str:
    """Run Whisper inference with Silero VAD to handle noisy audio segments."""
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        str(wav_path),
        language="pt",
        task="transcribe",
        beam_size=5,
        best_of=5,
        temperature=[0.0, 0.2, 0.4],
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 200,
        },
        initial_prompt=initial_prompt,
    )
    chunks: list[str] = [seg.text.strip() for seg in segments if seg.text.strip()]
    return "\n".join(chunks)


async def transcribe_pt_br(
    wav_path: Path,
    model_size: str = "large-v3-turbo",
    device: str = "cpu",
    compute_type: str = "int8",
    initial_prompt: str = "Transcrição em português do Brasil.",
) -> str:
    """Asynchronously transcribe a preprocessed WAV file into pt-BR text."""
    return await asyncio.to_thread(
        _transcribe_wav_sync,
        wav_path,
        model_size,
        device,
        compute_type,
        initial_prompt,
    )