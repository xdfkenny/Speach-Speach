# Speach-Speach · 中文 ⇄ Español ⇄ English

Real-time, **audio-native** speech-to-speech translation powered by
**Kyutai's [Moshi](https://kyutai.org/Moshi/)** (~7B, open-source, CC-BY-4.0)
running **fully locally** — no STT→text→TTS cascade, no cloud API.

Moshi is a speech LLM that *listens and speaks natively in audio* with
**~200 ms end-to-end latency** (160 ms theoretical), and it is
**multilingual**: 中文 · español · English (plus French & Russian).
You speak one language, it answers in the other — in your ear, live.

> 你说中文，它用西班牙语回答；你说西班牙语，它用中文回答。
> You can also mix in English either way: 中⇄英, es⇄en.

## How it works

```
🎤 mic ──24 kHz opus stream──▶ Moshi server (local GPU/CPU, ~200 ms)
                                   │  7B speech LLM: Mimi audio codec
                                   │  + inner transformer, multilingual
🔊 speaker ◀──streamed audio──────┘   (+ live text display of what it says)
```

- **Server** (`python -m moshi.server`): loads the model from HuggingFace and
  serves a WebSocket endpoint (+ optional browser UI on `http://localhost:8998/`).
- **Client** (`python -m moshi.client`): your mic in, your speaker out, and a
  live transcript of everything Moshi says.
- `main.py` starts both for you and manages the session.

## Translation direction (zh ⇄ es ⇄ en)

Moshi is a dialogue model, so the direction is set **in band** — you say one
instruction out loud at the start of the session, then just talk:

| `--pair` | you speak | you hear | say at start |
| --- | --- | --- | --- |
| `zh-es` | 中文 | español | “请把我说的一切都翻译成西班牙语，好吗？” |
| `es-zh` | español | 中文 | “Por favor, traduce todo lo que yo diga al chino.” |
| `zh-en` | 中文 | English | “请把我说的一切都翻译成英语，好吗？” |
| `en-zh` | English | 中文 | “Please translate everything I say into Chinese.” |
| `es-en` | español | English | “Por favor, traduce todo lo que yo diga al inglés.” |
| `en-es` | English | español | “Please translate everything I say into Spanish.” |
| `auto` | any | whatever it hears | none — ask in band: “tradúcelo al chino”, “translate into Chinese” |

The CLI prints the exact sentence for your pair, then waits for Enter.
If Moshi drifts back to the source language, just repeat the instruction.

## GPU via Docker (recommended when the host Python has no CUDA torch)

The model server only needs a GPU and a network — it does **not** need your
mic or speakers. So: model in Docker, audio on the host.

```bash
# 1. build + run the GPU server (first run downloads the ~8 GB model)
docker compose up --build        # or: docker build -t speach-speach . && docker run --rm --gpus all -p 8998:8998 -v moshi-models:/models speach-speach

# 2a. zero-install option: talk from the browser
#     → http://localhost:8998/  (click to allow the microphone)

# 2b. or the host mic client (moshi installed in a 3.10–3.12 venv, e.g. `.venv`):
.venv\Scripts\python main.py --pair zh-es --no-server
```

The q8 model fits a 16 GB card; for `moshika-bf16` you want 24 GB+.
`docker compose down` stops it; the model stays in the `moshi-models` volume.

> **Why `sts/server_fp32.py`?** The quantized q8 checkpoint must be loaded in
> float32 — its bitsandbytes int8 scales have to stay float32, and the stock
> `moshi.server` bfloat16/float16 load crashes at warmup (`weight_scb` dtype
> error). The image therefore runs our float32 entrypoint, which also keeps
> the model at ~9–10 GB instead of ~15 GB.

> **Host python note:** `moshi` pins `numpy<2.3`, which has no wheel for
> Python 3.14 — on 3.14, `pip install moshi` tries a source build and fails.
> Use Python 3.10–3.12 for the host client venv (3.10 works out of the box),
> or just use the browser UI (option 2a).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/mac: source .venv/bin/activate)
pip install -r requirements.txt   # installs moshi + torch + friends
```

First run downloads the model from HuggingFace (q8 ≈ 8 GB, bf16 ≈ 15–24 GB).

**Hardware**

| model flag | repo | VRAM | notes |
| --- | --- | --- | --- |
| `moshiko-q8` (default) | `kyutai/moshiko-pytorch-q8` | ~8 GB | 8-bit quantized; real-time on RTX 3080/40-series class |
| `moshika-bf16` | `kyutai/moshika-pytorch-bf16` | ~24 GB | full bf16, best quality |

CPU only (`--device cpu`) works with q8 but is **slower than real-time** —
fine for testing, not for conversation. No NVIDIA GPU? Apple Silicon users:
`pip install moshi_mlx` (MLX backend).

## Run

```bash
# live: speak Chinese, hear Spanish (default q8, auto-picks cuda if present)
python main.py --pair zh-es

# live: speak Spanish, hear Chinese, on a 24 GB GPU with the full-precision model
python main.py --pair es-zh --model moshika-bf16

# free-multilingual conversation; switch languages verbally anytime
python main.py --pair auto

# skip the browser UI assets download
python main.py --pair zh-es --no-web

# offline: translate a wav file instead of the mic
python main.py --wav hello_zh.wav --out hello_zh_translated.wav
```

While the session runs, the client prints every word Moshi speaks in real
time, and `http://localhost:8998/` gives you a browser mic interface
(skip with `--no-web`). Ctrl+C ends everything cleanly.

## Project layout

```
main.py             CLI: pair selection + session management
sts/
  pairing.py        the zh/es/en pairs + the in-band instruction sentences
  session.py        start/stop the Moshi server + mic client, offline mode
```

## Troubleshooting

- **`server did not open port`** — model still downloading on first run
  (watch the `[server]` log lines); raise the wait with `MoshiSession(start, wait_s=…)`.
- **Port already in use** — a previous session's server is still up:
  `Get-NetTCPConnection -LocalPort 8998` (Windows) / kill the stray process.
- **Moshi keeps answering in my language** — say the instruction again,
  more clearly; it's a language model, not a router.
- **Slow / choppy on GPU** — use q8 instead of bf16, close VRAM-hungry apps,
  or check `nvidia-smi` for another process eating memory.
- **torch errors on Windows** — make sure CUDA-capable torch was installed
  (`pip install torch --index-url https://download.pytorch.org/whl/cu124`
  if the default torch is CPU-only); moshi's own pin handles most cases.

## Credits & license

- Model: Kyutai **Moshi** 7B — CC-BY-4.0.
- Architecture idea (real-time STS with local + API backends):
  [Speech-To-Speech-Translation-real-time](https://github.com/rakeshutekar/Speech-To-Speech-Translation-real-time-).
