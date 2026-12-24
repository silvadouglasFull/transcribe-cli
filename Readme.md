# transcribe-cli

A containerized Python 3.11 CLI tool designed to extract audio from local video or audio files using FFmpeg, transcribe the content into `pt-BR` (Brazilian Portuguese) via `faster-whisper`, and refine the resulting text using a local model via Ollama. The goal is to produce `.txt` files ready for use by AI agents (e.g., for drafting social media posts or articles), all without requiring cloud uploads or incurring per-token costs.

## Architecture and Modules

```text
.
├── data
├── docker-compose.yml
├── Dockerfile
└── src
├── requirements.txt
└── transcribe_cli
├── audio.py
├── main.py
├── models.py
├── progress.py
├── refiner.py
└── transcriber.py
```

- **`main.py`**: Handles argument parsing (`argparse`), checks for existing output files, manages temporary directory creation, and orchestrates asynchronous execution (`asyncio`).
- **`audio.py`**: Inspects file duration using `ffprobe`, caches mono 16 kHz `.wav` files in the `/data` directory, and handles audio extraction/normalization via `ffmpeg`.
- **`transcriber.py`**: Performs local transcription in `pt-BR` using `WhisperModel` (`faster-whisper`) with a VAD (Voice Activity Detection) filter; execution is offloaded to a separate thread via `asyncio.to_thread`.
- **`refiner.py`**: Sends data asynchronously (`httpx`) to the Ollama `/api/chat` endpoint, utilizing structured output (`RefinedTranscript`), JSON fallbacks, and retry logic.
- **`models.py`**: Defines data contracts/models (e.g., `RefinedTranscript`).
- **`progress.py`**: Manages terminal-based progress tracking (`PipelineProgress` / `tqdm`). ## Infrastructure

- **Image (`Dockerfile`)**: Based on `python:3.11-slim`, with `ffmpeg` installed via `apt-get`, dependencies defined in `src/requirements.txt`, `PYTHONPATH=/app/src` set, and `ENTRYPOINT ["python", "-m", "transcribe_cli.main"]`.
- **Orchestration (`docker-compose.yml`)**:
- Runs as user `1000:1000` with `tty: true` and `stdin_open: true` to support interactive terminal prompts. 
- Connected to an external network named `ai-network`, linking the service to the `ollama` container/service. 
- Volumes: `/home/douglas/Videos:/videos` (input media), `./data:/data` (for `.wav` cache and transcriptions), and `./.cache:/app/.cache` (for model/Hugging Face cache). 
- Default variables: `OLLAMA_URL=http://ollama:11434`, `OLLAMA_MODEL=qwen2.5:1.5b`, `WHISPER_MODEL=large-v3-turbo`, `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8`. ## How to Run

### 1. Build the image

```bash
docker compose build
```

### 2. Transcribe and refine via Docker Compose

```bash
docker compose run --rm transcrever \
--path /videos/my-video.mp4 \
--output /data/my-video.txt
```

### 3. Useful options

```bash
# Without the refinement step via Ollama
docker compose run --rm transcrever \
--path /videos/my-video.mp4 \
--output /data/my-video.txt \
--no-refine

# Overriding the Ollama and Whisper models
docker compose run --rm transcrever \
--path /videos/my-video.mp4 \
--output /data/my-video.txt \
--ollama-model qwen2.5:1.5b \
--whisper-model large-v3-turbo
```

## Known Limitations

- The `.wav` cache in `audio.py` reuses complete extractions of matching duration; interrupting the process with `Ctrl+C` forces the extraction to restart from scratch.
- The `ai-network` network must exist beforehand (`docker network create ai-network`), and the `ollama` service must be accessible within it.

### Critical areas for improvement

- **Security/Permissions**: The `user: "1000:1000"` setting assumes fixed UID/GID values ​​from the host; on other machines, this may cause write permission conflicts in `./data` or `./.cache`.
- **Concurrency**: While `audio.py` and `transcriber.py` offload blocking operations to threads, there is no concurrency control for multiple simultaneous executions attempting to write to the same cache file in `/data`. - **Latency and resilience**: The `timeout_seconds=180.0` setting in `refiner.py` may trigger a timeout for long videos when running on a CPU; consider configuring the Ollama timeout/URL via CLI or environment variables, and validating the availability of the network/service before starting the pipeline.