#!/usr/bin/env python3
"""Speach-Speach: real-time Chinese ⇄ Spanish ⇄ English speech-to-speech
translation, powered by Kyutai Moshi (~7B, local, ~200 ms latency).

Examples:
    python main.py                          # live session, auto mode, q8 on the best device
    python main.py --pair zh-es             # you speak Chinese, hear Spanish
    python main.py --pair en-zh --model moshika-bf16
    python main.py --pair es-zh --no-web --port 9001
    python main.py --wav hello_zh.wav --out hello_zh.wav   # offline file conversion
"""
import argparse
import sys

from sts.pairing import AUTO, PAIRS
from sts.session import MODELS, MoshiSession, run_offline


def parse_args(argv: list | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-time speech-to-speech translation (zh ⇄ es ⇄ en) with Kyutai Moshi.",
    )
    p.add_argument("--pair", choices=["auto", *sorted(PAIRS)], default="auto",
                   help="translation direction; 'auto' = free multilingual conversation")
    p.add_argument("--model", choices=sorted(MODELS), default="moshiko-q8",
                   help="moshiko-q8 ≈ 8 GB VRAM (default) · moshika-bf16 ≈ 24 GB VRAM, best quality")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="device for the model (auto = cuda if available, else cpu)")
    p.add_argument("--half", action="store_true",
                   help="run float16 instead of bfloat16 (older GPUs)")
    p.add_argument("--port", type=int, default=8998, help="port for the local server")
    p.add_argument("--host", default="localhost", help="server host")
    p.add_argument("--no-web", action="store_true",
                   help="skip the browser Web UI (skip its assets download)")
    p.add_argument("--no-server", action="store_true",
                   help="don't start a model server: connect to an already-running one "
                        "(e.g. the Docker GPU server on port 8998) and only run the mic client here")
    p.add_argument("--wav", default="", metavar="IN_WAV",
                   help="offline mode: convert a wav file instead of using the mic")
    p.add_argument("--out", default="", metavar="OUT_WAV",
                   help="offline mode: where to write the translated audio")
    p.add_argument("--python", default=None, metavar="PY",
                   help="python interpreter to run moshi with (default: the one running this)")
    return p.parse_args(argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv)

    # -- offline file mode ------------------------------------------------
    if args.wav:
        return run_offline(args.wav, args.out, model=args.model,
                           device=args.device, half=args.half, python=args.python)

    # -- live mic session ---------------------------------------------------
    pair = AUTO if args.pair == "auto" else PAIRS[args.pair]
    session = MoshiSession(model=args.model, device=args.device, port=args.port,
                           host=args.host, half=args.half, web_ui=not args.no_web,
                           no_server=args.no_server,
                           python=args.python)

    print(f"\n[Speach-Speach] pair={pair.key} · model={args.model} · device={session.device}")
    if pair.instruction:
        print(f"  🗣 At session start, say out loud (in {pair.source}):")
        print(f"      “{pair.instruction}”")
        print(f"  then just talk — Moshi answers in {pair.target}.")
    else:
        print("  🗣 Auto mode: Moshi answers in the language it hears.")
        print("      Ask in band to switch, e.g. “tradúcelo al chino” / “translate into Chinese”.")

    try:
        session.start()
    except KeyboardInterrupt:
        print("\n[Moshi] cancelled.")
        session.stop()
        return 1
    input("  ⏎ Press Enter to open the mic (or Ctrl+C to cancel)…")
    try:
        rc = session.join()
    except KeyboardInterrupt:
        print("\n[Moshi] stopped by user.")
        rc = 130
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
