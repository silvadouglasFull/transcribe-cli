# src/transcribe_cli/audio.py
"""Audio extraction and noise-resilient preprocessing via FFmpeg."""

import asyncio
import subprocess
from pathlib import Path


def _extract_and_clean_wav_sync(input_path: Path, output_wav: Path) -> None:
    """Extract mono 16kHz PCM WAV with high-pass and loudness normalization."""
    # highpass removes low-frequency rumble; loudnorm normalizes speech level fast
    audio_filter = "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-af",
        audio_filter,
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({result.returncode}): {result.stderr.strip()}")


async def prepare_audio_for_asr(input_path: Path, work_dir: Path) -> Path:
    """Asynchronously convert video or audio file into a 16kHz mono WAV."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input media not found: {input_path}")
    cleaned_wav = work_dir / "preprocessed_16k.wav"
    await asyncio.to_thread(_extract_and_clean_wav_sync, input_path, cleaned_wav)
    return cleaned_wav