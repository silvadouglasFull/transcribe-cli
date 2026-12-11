# src/transcribe_cli/main.py
"""CLI entrypoint for media extraction, pt-BR transcription, and Ollama cleanup."""

import argparse
import asyncio
import os
import sys
import tempfile
from pathlib import Path

from tqdm import tqdm

from transcribe_cli.audio import prepare_audio_for_asr
from transcribe_cli.progress import PipelineProgress
from transcribe_cli.refiner import refine_transcript_with_ollama
from transcribe_cli.transcriber import _format_mm_ss, output_exists_in_data, transcribe_pt_br


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser supporting --path and --output."""
    parser = argparse.ArgumentParser(
        prog="transcrever",
        description="Extrai áudio de vídeo/áudio, transcreve em pt-BR e refina via Ollama.",
    )
    parser.add_argument(
        "--path",
        required=True,
        type=Path,
        help="Caminho do arquivo de vídeo ou áudio de entrada.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Caminho do arquivo .txt de saída.",
    )
    parser.add_argument(
        "--wav-dir",
        default=Path(os.getenv("WAV_CACHE_DIR", "/data")),
        type=Path,
        help="Diretório para salvar e reutilizar o .wav extraído (padrão: /data).",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_URL", "http://ollama:11434"),
        help="URL base da API local do Ollama (padrão: http://ollama:11434).",
    )
    parser.add_argument(
        "--ollama-model",
        default=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        help="Modelo no Ollama para correção textual (padrão: qwen2.5:1.5b).",
    )
    parser.add_argument(
        "--whisper-model",
        default=os.getenv("WHISPER_MODEL", "large-v3-turbo"),
        help="Modelo Faster-Whisper (padrão: large-v3-turbo).",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Desativa o pós-processamento via Ollama.",
    )
    return parser


def _prompt_overwrite_existing_output(output_path: Path) -> bool:
    """Ask user whether to overwrite existing transcript file or abort pipeline."""
    existing_file = Path("/data") / output_path.name
    prompt = (
        f"\nTranscrição já encontrada em '{existing_file}'. "
        "Deseja sobrescrever refazendo a transcrição [s] ou não fazer nada [n]? [s/N]: "
    )
    while True:
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            return False

        if answer in ("s", "sim", "y", "yes"):
            return True
        if answer in ("", "n", "nao", "não", "no"):
            return False

        tqdm.write("Opção inválida. Digite 's' para refazer e sobrescrever ou 'n' para não fazer nada.")


async def _run_pipeline(args: argparse.Namespace) -> None:
    """Execute preprocessing, transcription, optional Ollama refinement, and write output."""
    if output_exists_in_data(args.output):
        should_overwrite = await asyncio.to_thread(
            _prompt_overwrite_existing_output,
            args.output,
        )
        if not should_overwrite:
            print("Nenhuma ação realizada. Encerrando.")
            return

    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    total_steps = 2 if args.no_refine else 3

    with (
        tempfile.TemporaryDirectory(prefix="transcrever_") as tmp_dir,
        PipelineProgress(total_steps=total_steps, description="Preparando áudio") as progress,
    ):
        work_dir = Path(tmp_dir)
        wav_path = await prepare_audio_for_asr(
            input_path=args.path,
            work_dir=work_dir,
            wav_cache_dir=args.wav_dir,
        )
        progress.step("Transcrevendo áudio (pt-BR)")

        def _on_transcription_progress(fraction: float, current_sec: float, total_sec: float) -> None:
            elapsed_fmt = _format_mm_ss(current_sec)
            total_fmt = _format_mm_ss(total_sec)
            progress.set_subprogress(fraction, suffix=f"{elapsed_fmt}/{total_fmt}")

        raw_text = await transcribe_pt_br(
            wav_path=wav_path,
            model_size=args.whisper_model,
            device=device,
            compute_type=compute_type,
            on_progress=_on_transcription_progress,
        )
        progress.clear_subprogress()
        progress.step("Refinando texto no Ollama" if not args.no_refine else "Salvando arquivo")

        final_text = raw_text
        if not args.no_refine:
            refined = await refine_transcript_with_ollama(
                raw_text=raw_text,
                ollama_url=args.ollama_url,
                model=args.ollama_model,
            )
            final_text = refined.corrected_text
            progress.step("Salvando arquivo", advance=0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(final_text + "\n", encoding="utf-8")


def entrypoint() -> None:
    """Synchronous CLI entrypoint invoked by console_scripts."""
    args = _build_parser().parse_args()
    try:
        asyncio.run(_run_pipeline(args))
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    entrypoint()