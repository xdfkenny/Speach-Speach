# Speach-Speach

<p align="center">
  <a href="https://github.com/xdfkenny/Speach-Speach/actions/workflows/ci.yml"><img src="https://github.com/xdfkenny/Speach-Speach/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10--3.12-3776AB.svg" alt="Python 3.10-3.12" /></a>
  <a href="https://kyutai.org/Moshi/"><img src="https://img.shields.io/badge/Moshi-7B%20CC--BY--4.0-orange.svg" alt="Moshi 7B" /></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-CUDA%2012.8-2496ED.svg" alt="Docker CUDA 12.8" /></a>
</p>

> Local, audio-native real-time speech-to-speech translation (中文 ⇄ Español ⇄ English) powered by Kyutai Moshi.

**Speach-Speach** runs **Kyutai Moshi** (~7B, open-source, CC-BY-4.0) completely locally — no STT → text → TTS cascade and no cloud API. Moshi listens and speaks natively in audio at **~200 ms end-to-end latency** (160 ms theoretical): speak Chinese and hear Spanish, speak Spanish and hear Chinese, or mix in English live.

---

## Features

- **Audio-native translation** — streams 24 kHz Opus audio directly to Moshi's Mimi codec + inner transformer with ~200 ms latency and live transcript output.
- **Six directed language pairs + auto mode** — `zh-es`, `es-zh`, `zh-en`, `en-zh`, `es-en`, `en-es`, and `auto` (free multilingual conversation) with in-band start prompts printed by the CLI.
- **Docker GPU server + host audio split** — runs CUDA inference inside Docker (`pytorch:2.9.0-cuda12.8-cudnn9-runtime`) while your mic stays on the host via either the browser UI (`http://localhost:8998/`) or the host mic client (`--no-server`).
- **Float32 `q8` server entrypoint** — `sts/server_fp32.py` keeps bitsandbytes int8 scale coefficients (`weight_scb`) in `float32`, preventing the stock `moshi.server` `bfloat16`/`float16` warmup crash and keeping VRAM at ~9–10 GB.
- **Single-process session manager** — `main.py` starts the model server, tails logs, fails fast on early server exit, opens the mic client once ready, and tears down both cleanly on `Ctrl+C`.
- **Offline WAV conversion** — `--wav in.wav [--out out.wav]` runs one-shot file inference without a microphone.

---

## Architecture

```mermaid
graph LR
  MIC[Host Microphone · 24 kHz Opus] -->|WebSocket :8998| SRV[Moshi Server · sts/server_fp32.py or moshi.server]
  WEB[Browser UI · localhost:8998] <-->|WebSocket| SRV
  SRV --> MODEL[Kyutai Moshi 7B · Mimi codec + LM]
  SRV -->|Opus audio + text tokens| SPK[Host Speaker + Live Transcript]
```

### Translation pairs (`--pair`)

Moshi is a dialogue model, so translation direction is set **in band** — say the printed instruction once at session start, then talk normally:

| `--pair` | You speak | You hear | Start instruction |
|---|---|---|---|
| `zh-es` | 中文 | español | "请把我说的一切都翻译成西班牙语，好吗？" |
| `es-zh` | español | 中文 | "Por favor, traduce todo lo que yo diga al chino." |
| `zh-en` | 中文 | English | "请把我说的一切都翻译成英语，好吗？" |
| `en-zh` | English | 中文 | "Please translate everything I say into Chinese." |
| `es-en` | español | English | "Por favor, traduce todo lo que yo diga al inglés." |
| `en-es` | English | español | "Please translate everything I say into Spanish." |
| `auto` | any | matched | none — ask verbally: *"tradúcelo al chino"*, *"translate into Chinese"* |

---

## Repository layout

```text
main.py                 CLI entrypoint: pair selection, live session, offline WAV mode
sts/
  pairing.py            zh/es/en Pair definitions and in-band instruction strings
  session.py            MoshiSession lifecycle (server + mic client) and run_offline()
  server_fp32.py        float32 Moshi WebSocket server for quantized moshiko-q8 checkpoints
tests/
  test_sts.py           unit tests for CLI args, language pairs, command builders, and failure paths
Dockerfile              CUDA 12.8 GPU server image (runs sts/server_fp32.py)
docker-compose.yml      compose service with persistent moshi-models HuggingFace cache volume
requirements.txt        moshi dependency pin and Python 3.10–3.12 note
```

---

## Getting started

### Prerequisites

| Tool | Version | Used for |
|---|---|---|
| Docker + NVIDIA Container Toolkit | latest | recommended GPU server (no host CUDA setup) |
| Python | 3.10–3.12 | host mic client or local inference |
| NVIDIA GPU | 12–16 GB VRAM (`q8`) · 24 GB+ (`bf16`) | real-time inference |

> [!NOTE]
> `moshi` pins `numpy<2.3`, which has no prebuilt wheel for Python 3.14. Use Python 3.10–3.12 for the host `.venv`, or run the server in Docker and use the browser UI at `http://localhost:8998/` with zero host Python installs.

### GPU via Docker (recommended)

```bash
git clone https://github.com/xdfkenny/Speach-Speach.git && cd Speach-Speach

# 1. Start the GPU server (first run downloads ~8 GB into the moshi-models volume)
docker compose up --build

# 2a. Talk from the browser: http://localhost:8998/
# 2b. Or attach the host mic client:
python main.py --pair zh-es --no-server
```

### Local Python setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python main.py --pair zh-es                         # default moshiko-q8 (~8 GB VRAM)
python main.py --pair es-zh --model moshika-bf16    # full bf16 (~24 GB VRAM)
python main.py --pair auto --no-web                 # skip browser UI assets
python main.py --wav in.wav --out out.wav           # offline WAV conversion
```

---

## Development

| Area | Command |
|---|---|
| Unit tests | `python -m unittest discover -s tests -v` |
| Syntax check | `python -m py_compile main.py sts/__init__.py sts/pairing.py sts/session.py sts/server_fp32.py` |

---

## Troubleshooting

- **`server did not open port`** — first run is still downloading the ~8 GB checkpoint from HuggingFace; watch the `[server]` log output.
- **Port `8998` already in use** — a previous Moshi server is still running; stop it or pass `--port 9001`.
- **Moshi drifts back to the source language** — repeat the start instruction clearly; it is an audio dialogue LLM, not a deterministic router.
- **Slow or choppy audio** — switch from `moshika-bf16` to `moshiko-q8` and check `nvidia-smi` for VRAM contention. CPU mode (`--device cpu`) works for smoke tests but is slower than real time.

---

## Credits

- Model: Kyutai [Moshi](https://kyutai.org/Moshi/) 7B (CC-BY-4.0).
- Inspired by [Speech-To-Speech-Translation-real-time](https://github.com/rakeshutekar/Speech-To-Speech-Translation-real-time-).

---

<p align="center">
  <sub>Speach-Speach · Local, low-latency multilingual speech-to-speech translation.</sub>
</p>
