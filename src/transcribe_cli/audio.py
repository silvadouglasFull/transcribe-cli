# src/transcribe_cli/audio.py
"""Audio extraction, MP3 caching in /data, and ASR WAV preprocessing via FFmpeg."""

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


def _has_matching_duration(source_path: Path, candidate_mp3: Path) -> bool:
    """Check whether existing MP3 matches source media duration within tolerance."""
    source_duration = _probe_duration_seconds(source_path)
    mp3_duration = _probe_duration_seconds(candidate_mp3)
    if source_duration is None or mp3_duration is None:
        return False
    return abs(source_duration - mp3_duration) <= DURATION_TOLERANCE_SECONDS


def _extract_mp3_sync(input_path: Path, output_mp3: Path) -> None:
    """Extract audio track from media file into an MP3 file."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        str(output_mp3),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg MP3 extraction failed ({result.returncode}): {result.stderr.strip()}")


def _convert_to_asr_wav_sync(source_audio_path: Path, output_wav: Path) -> None:
    """Convert audio file into mono 16kHz PCM WAV with high-pass and loudnorm."""
    audio_filter = "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_audio_path),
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
        raise RuntimeError(f"FFmpeg WAV conversion failed ({result.returncode}): {result.stderr.strip()}")


def _prompt_skip_existing_mp3(mp3_path: Path) -> bool:
    """Ask user interactively whether to reuse an existing MP3 with matching duration."""
    prompt = (
        f"\nArquivo '{mp3_path}' encontrado com a mesma duração do vídeo. "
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
    mp3_cache_dir: Path = Path("/data"),
) -> Path:
    """Ensure MP3 exists in mp3_cache_dir and return a 16kHz mono WAV in work_dir."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input media not found: {input_path}")

    cached_mp3 = mp3_cache_dir / f"{input_path.stem}.mp3"
    should_skip_extraction = False

    if cached_mp3.is_file():
        same_duration = await asyncio.to_thread(
            _has_matching_duration,
            input_path,
            cached_mp3,
        )
        if same_duration:
            should_skip_extraction = await asyncio.to_thread(
                _prompt_skip_existing_mp3,
                cached_mp3,
            )

    if not should_skip_extraction:
        await asyncio.to_thread(_extract_mp3_sync, input_path, cached_mp3)

    cleaned_wav = work_dir / "preprocessed_16k.wav"
    await asyncio.to_thread(_convert_to_asr_wav_sync, cached_mp3, cleaned_wav)
    return cleaned_wav