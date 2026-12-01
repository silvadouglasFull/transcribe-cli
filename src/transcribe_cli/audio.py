# src/transcribe_cli/audio.py
"""Audio extraction, WAV caching in /data, and ASR WAV preprocessing via FFmpeg."""

import asyncio
import json
import subprocess
from pathlib import Path

from tqdm import tqdm

DURATION_TOLERANCE_SECONDS = 1.5


def _probe_duration_seconds(media_path: Path) -> float | None:
    """Return media duration in seconds using ffprobe, or None if unavailable."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None

    try:
        payload = json.loads(result.stdout)
        duration_raw = payload.get("format", {}).get("duration")
        if duration_raw is None:
            return None
        return float(duration_raw)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def _has_matching_duration(source_path: Path, candidate_wav: Path) -> bool:
    """Check whether existing WAV matches source media duration within tolerance."""
    source_duration = _probe_duration_seconds(source_path)
    wav_duration = _probe_duration_seconds(candidate_wav)
    if source_duration is None or wav_duration is None:
        return False
    return abs(source_duration - wav_duration) <= DURATION_TOLERANCE_SECONDS


def _extract_and_clean_wav_sync(input_path: Path, output_wav: Path) -> None:
    """Extract mono 16kHz PCM WAV with high-pass and loudness normalization."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"FFmpeg WAV extraction failed ({result.returncode}): {result.stderr.strip()}")


def _prompt_skip_existing_wav(wav_path: Path) -> bool:
    """Ask user interactively whether to reuse an existing WAV with matching duration."""
    prompt = (
        f"\nArquivo '{wav_path}' encontrado com a mesma duração do vídeo. "
        "Deseja pular a extração de áudio? [S/n]: "
    )
    while True:
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            return True

        if answer in ("", "s", "sim", "y", "yes"):
            return True
        if answer in ("n", "nao", "não", "no"):
            return False

        tqdm.write("Resposta inválida. Digite 's' para pular ou 'n' para extrair novamente.")


async def prepare_audio_for_asr(
    input_path: Path,
    work_dir: Path,
    wav_cache_dir: Path = Path("/data"),
) -> Path:
    """Ensure preprocessed 16kHz mono WAV exists in wav_cache_dir and return its path."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input media not found: {input_path}")

    cached_wav = wav_cache_dir / f"{input_path.stem}.wav"
    should_skip_extraction = False

    if cached_wav.is_file():
        same_duration = await asyncio.to_thread(
            _has_matching_duration,
            input_path,
            cached_wav,
        )
        if same_duration:
            should_skip_extraction = await asyncio.to_thread(
                _prompt_skip_existing_wav,
                cached_wav,
            )

    if not should_skip_extraction:
        await asyncio.to_thread(_extract_and_clean_wav_sync, input_path, cached_wav)

    return cached_wav