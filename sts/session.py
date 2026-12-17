"""Start a local Moshi session: model server + mic client, as one process tree.

Upstream usage is two commands —
    python -m moshi.server   # loads the 7B model, serves WebSocket + optional Web UI
    python -m moshi.client   # streams mic in (opus), speaker out, prints Moshi's text
This module runs them as a session: start the server, tail its logs, wait for
the port, then hand the mic to the client and tear everything down on exit.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# Moshi variants (HuggingFace repos usable with `--hf-repo`).
MODELS: dict[str, str] = {
    "moshiko-q8": "kyutai/moshiko-pytorch-q8",     # 8-bit quantized, ~8 GB VRAM — default
    "moshika-bf16": "kyutai/moshika-pytorch-bf16",  # full bf16, ~24 GB VRAM, best quality
}

SERVER_MODULE = "moshi.server"
CLIENT_MODULE = "moshi.client"
OFFLINE_MODULE = "moshi.run_inference"


def default_device() -> str:
    """CUDA when available, otherwise CPU (slower than real-time)."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class MoshiSession:
    def __init__(
        self,
        model: str = "moshiko-q8",
        device: str = "auto",
        port: int = 8998,
        host: str = "localhost",
        half: bool = False,
        web_ui: bool = True,
        no_server: bool = False,
        python: str | None = None,
    ) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
        self.model = model
        self.repo = MODELS[model]
        self.device = default_device() if device == "auto" else device
        self.port = port
        self.host = host
        self.half = half
        self.web_ui = web_ui
        self.no_server = no_server
        self.python = python or sys.executable
        self._server: subprocess.Popen | None = None
        self._client: subprocess.Popen | None = None

    # -- commands -------------------------------------------------------

    def _server_cmd(self) -> list[str]:
        cmd = [
            self.python, "-m", SERVER_MODULE,
            "--host", self.host,
            "--port", str(self.port),
            "--hf-repo", self.repo,
            "--device", self.device,
        ]
        if self.half:
            cmd.append("--half")
        if not self.web_ui:
            cmd += ["--static", "none"]
        return cmd

    def _client_cmd(self) -> list[str]:
        return [self.python, "-m", CLIENT_MODULE, "--host", self.host, "--port", str(self.port)]

    # -- lifecycle ------------------------------------------------------

    def start(self, wait_s: int = 900) -> None:
        """Start the model server and block until its port accepts connections.

        With ``no_server=True`` the server must already be running elsewhere
        (e.g. Docker on the GPU) — we just verify the port is reachable.
        """
        if self.no_server:
            print(
                f"[Moshi] no-server: expecting a running server at "
                f"http://{self.host}:{self.port} (start it first, e.g. `docker run …`)"
            )
            deadline = time.time() + 30
            while True:
                try:
                    with socket.create_connection((self.host, self.port), timeout=0.5):
                        print(f"[Moshi] external server reachable on {self.host}:{self.port}")
                        return
                except OSError:
                    if time.time() > deadline:
                        raise TimeoutError(
                            f"no Moshi server on {self.host}:{self.port} — start one first "
                            f"(docker run --rm --gpus all -p {self.port}:{self.port} speach-speach)"
                        )
                    time.sleep(1.5)
            return

        print(
            f"\n[Moshi] server: {self.repo} on {self.device}"
            + (" (float16)" if self.half else " (bfloat16)")
        )
        print(f"[Moshi] first run downloads the model from HuggingFace (~8 GB for q8)")
        self._server = subprocess.Popen(
            self._server_cmd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=self._tail_server, daemon=True).start()

        t0 = time.time()
        while True:
            if self._server.poll() is not None:
                rc = self._server.returncode
                self.stop()
                raise RuntimeError(f"Moshi server exited early with code {rc}")
            try:
                with socket.create_connection((self.host, self.port), timeout=0.5):
                    print(f"[Moshi] server ready on http://{self.host}:{self.port}")
                    return
            except OSError:
                if time.time() - t0 > wait_s:
                    self.stop()
                    raise TimeoutError(f"server did not open port {self.port} in {wait_s}s")
                time.sleep(1.5)

    def _tail_server(self) -> None:
        assert self._server is not None and self._server.stdout is not None
        for line in self._server.stdout:
            print(f"  [server] {line}", end="")

    def join(self) -> int:
        """Run the mic client (inherits our stdout) and block until it exits."""
        print(f"[Moshi] starting mic client — speak now; Ctrl+C ends the session")
        self._client = subprocess.Popen(self._client_cmd())
        try:
            rc = self._client.wait()
        finally:
            self.stop()
        return rc

    def stop(self) -> None:
        for proc, name in ((self._client, "client"), (self._server, "server")):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                print(f"[Moshi] stopped {name}")
        self._client = None
        self._server = None


def run_offline(
    wav_in: str,
    wav_out: str = "",
    model: str = "moshiko-q8",
    device: str = "auto",
    half: bool = False,
    python: str | None = None,
) -> int:
    """One-shot file conversion: `python -m moshi.run_inference in.wav [out.wav]`.

    Note: for live-model translation, the instruction ("traduce todo lo que
    diga al chino") must be *inside* the input audio — say it first in the file.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    cmd = [
        python or sys.executable, "-m", OFFLINE_MODULE,
        "--hf-repo", MODELS[model],
        "--device", default_device() if device == "auto" else device,
    ]
    if half:
        cmd.append("--half")
    cmd.append(wav_in)
    if wav_out:
        cmd.append(wav_out)
    print(f"[Moshi] offline: {Path(wav_in).name} → {wav_out or '(text only)'}")
    return subprocess.call(cmd)
