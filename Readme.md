# transcribe-cli

CLI em Python 3.11 conteinerizada para extrair áudio de vídeos/áudios locais via FFmpeg, transcrever em `pt-BR` com `faster-whisper` e refinar o texto em um modelo local via Ollama. O objetivo é gerar arquivos `.txt` prontos para alimentar agentes de IA (por exemplo, geração de rascunhos de posts) sem upload em nuvem ou custo por token.

## Arquitetura e Módulos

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
