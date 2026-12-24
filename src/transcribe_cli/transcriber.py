# src/transcribe_cli/transcriber.py
"""Speech-to-text transcription in Brazilian Portuguese using Faster-Whisper."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from faster_whisper import WhisperModel

ProgressCallback = Callable[[float, float, float], None]


def output_exists_in_data(output_path: Path, data_dir: Path = Path("/data")) -> bool:
    """Return True if a file with output_path's filename exists inside data_dir."""
    candidate = data_dir / output_path.name
    return candidate.is_file()


def _format_mm_ss(seconds: float) -> str:
    """Format seconds into MM:SS for compact CLI progress display."""
    safe_seconds = max(0, int(seconds))
    minutes, secs = divmod(safe_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def _transcribe_wav_sync(
    wav_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    initial_prompt: str,
    on_progress: ProgressCallback | None = None,
) -> str:
    """Run Whisper inference with Silero VAD and report timestamp progress."""
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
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

    duration = float(getattr(info, "duration", 0.0) or 0.0)
    chunks: list[str] = []

    for seg in segments:
        text = seg.text.strip()
        if text:
            chunks.append(text)
        if on_progress is not None and duration > 0.0:
            current_end = min(float(seg.end), duration)
            fraction = max(0.0, min(1.0, current_end / duration))
            on_progress(fraction, current_end, duration)

    if on_progress is not None and duration > 0.0:
        on_progress(1.0, duration, duration)

    return "\n".join(chunks)


async def transcribe_pt_br(
    wav_path: Path,
    model_size: str = "large-v3-turbo",
    device: str = "cpu",
    compute_type: str = "int8",
    initial_prompt: str = "Transcrição em português do Brasil.",
    on_progress: ProgressCallback | None = None,
) -> str:
    """Asynchronously transcribe a preprocessed WAV file into pt-BR text."""
    loop = asyncio.get_running_loop()

    def _thread_progress(fraction: float, current_sec: float, total_sec: float) -> None:
        if on_progress is None:
            return
        loop.call_soon_threadsafe(on_progress, fraction, current_sec, total_sec)

    return await asyncio.to_thread(
        _transcribe_wav_sync,
        wav_path,
        model_size,
        device,
        compute_type,
        initial_prompt,
        _thread_progress if on_progress is not None else None,
    )