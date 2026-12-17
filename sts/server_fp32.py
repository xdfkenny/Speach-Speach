"""Moshi server for the quantized moshiko-q8 model, run in float32.

Why not `python -m moshi.server`? The stock server loads in bfloat16 (or
float16 with --half). The q8 checkpoint's bitsandbytes dequantization keeps
float32 scale coefficients (`weight_scb`); the loader's dtype cast corrupts
them and warmup crashes with:
    RuntimeError: Expected `weight_scb` to have type float, but got bfloat16.
float32 is the safe dtype for q8 (int8 weights stay int8, scales stay
float32), and it keeps the model at ~9-10 GB instead of ~15 GB.

ServerState below is copied from moshi/server.py (Kyutai, CC-BY-4.0) with
the trailing auto-main() removed; see upstream:
https://github.com/kyutai-labs/moshi
"""
from __future__ import annotations

import argparse
import asyncio
import os
import ssl
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from aiohttp import web
from huggingface_hub import hf_hub_download
import numpy as np
import sentencepiece
import sphn
import torch

from moshi.client_utils import log
from moshi.models import loaders, MimiModel, LMGen, LMModel
from moshi.run_inference import get_condition_tensors


@dataclass
class ServerState:
    model_type: str
    mimi: MimiModel
    text_tokenizer: sentencepiece.SentencePieceProcessor
    lm_gen: LMGen
    lock: asyncio.Lock

    def __init__(self, model_type: str, mimi: MimiModel,
                 text_tokenizer: sentencepiece.SentencePieceProcessor,
                 lm: LMModel, cfg_coef: float,
                 device: str | torch.device, **kwargs) -> None:
        self.model_type = model_type
        self.mimi = mimi
        self.text_tokenizer = text_tokenizer
        condition_tensors = get_condition_tensors(model_type, lm, batch_size=1, cfg_coef=cfg_coef)
        self.lm_gen = LMGen(lm, cfg_coef=cfg_coef, condition_tensors=condition_tensors, **kwargs)

        self.device = device
        self.frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.lock = asyncio.Lock()

        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)

    def warmup(self) -> None:
        for _chunk in range(4):
            chunk = torch.zeros(1, 1, self.frame_size, dtype=torch.float32, device=self.device)
            codes = self.mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = self.lm_gen.step(codes[:, :, c: c + 1])
                if tokens is None:
                    continue
                _ = self.mimi.decode(tokens[:, 1:])
        torch.cuda.synchronize() if self.device == "cuda" else None

    async def decode_and_send(self, tokens: torch.Tensor,
                              ws: aiohttp.web.WebSocketResponse,
                              opus_writer: sphn.OpusStreamWriter) -> None:
        assert tokens.shape[1] == self.lm_gen.lm_model.dep_q + 1
        main_pcm = self.mimi.decode(tokens[:, 1:])
        main_pcm = main_pcm.cpu()
        opus_bytes = opus_writer.append_pcm(main_pcm[0, 0].numpy())
        if len(opus_bytes) > 0:
            await ws.send_bytes(b"\x01" + opus_bytes)
        text_token = tokens[0, 0, 0].item()
        if text_token not in (0, 3):
            _text = self.text_tokenizer.id_to_piece(text_token)
            _text = _text.replace("\u2581", " ")
            msg = b"\x02" + bytes(_text, encoding="utf8")
            log("info", f"text token '{_text}'")
            await ws.send_bytes(msg)

    async def recv_loop(self, ws: aiohttp.web.WebSocketResponse,
                        opus_reader: sphn.OpusStreamReader,
                        opus_writer: sphn.OpusStreamWriter) -> None:
        all_pcm_data: np.ndarray | None = None
        skip_frames = 1
        try:
            async for message in ws:
                if message.type == aiohttp.WSMsgType.ERROR:
                    log("error", f"{ws.exception()}")
                    break
                elif message.type == aiohttp.WSMsgType.CLOSED:
                    break
                elif message.type != aiohttp.WSMsgType.BINARY:
                    log("warning", f"unexpected message type {message.type}")
                    continue
                message = message.data
                if not isinstance(message, bytes):
                    log("warning", f"unsupported message type {type(message)}")
                    continue
                if len(message) == 0:
                    log("warning", "empty message")
                    continue
                kind = message[0]
                if kind == 1:  # audio
                    payload = message[1:]
                    pcm = opus_reader.append_bytes(payload)
                    if pcm.shape[-1] == 0:
                        continue
                    if all_pcm_data is None:
                        all_pcm_data = pcm
                    else:
                        all_pcm_data = np.concatenate((all_pcm_data, pcm))
                    while all_pcm_data.shape[-1] >= self.frame_size:
                        be = time.time()
                        chunk = all_pcm_data[:self.frame_size]
                        all_pcm_data = all_pcm_data[self.frame_size:]
                        chunk = torch.from_numpy(chunk)
                        chunk = chunk.to(device=self.device)[None, None]
                        codes = self.mimi.encode(chunk)
                        if skip_frames:
                            # The first input audio frame is ignored: from the
                            # model's viewpoint it is in the past. We still
                            # `mimi.encode` it for simplicity, however as the
                            # first encoded frame has a specific structure
                            # (due to the left padding), we reset the
                            # streaming state of the encoder to reapply the
                            # padding on the next call.
                            self.mimi.reset_streaming()
                            skip_frames -= 1
                        for c in range(codes.shape[-1]):
                            tokens = self.lm_gen.step(codes[:, :, c: c + 1])
                            if tokens is None:
                                continue
                            await self.decode_and_send(tokens, ws, opus_writer)
                        log("info", f"frame handled in {1000 * (time.time() - be):.1f}ms")
                else:
                    log("warning", f"unknown message kind {kind}")
        finally:
            log("info", "connection closed")

    async def handle_chat(self, request: aiohttp.web.Request) -> aiohttp.web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        log("info", "accepted connection")
        async with self.lock:
            opus_writer = sphn.OpusStreamWriter(self.mimi.sample_rate)
            opus_reader = sphn.OpusStreamReader(self.mimi.sample_rate)
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            # Send the handshake.
            await ws.send_bytes(b"\x00")
            await self.recv_loop(ws, opus_reader, opus_writer)
        log("info", "done with connection")
        return ws


def seed_all(seed: int) -> None:
    import random

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost", type=str)
    parser.add_argument("--port", default=8998, type=int)
    parser.add_argument("--static", type=str, default=None,
                        help="Web UI assets dir; pass 'none' to skip the download")
    parser.add_argument("--tokenizer", type=str, help="Path to a local tokenizer file.")
    parser.add_argument("--moshi-weight", type=str, help="Path to a local checkpoint file for Moshi.")
    parser.add_argument("--mimi-weight", type=str, help="Path to a local checkpoint file for Mimi.")
    parser.add_argument("--hf-repo", type=str, default="kyutai/moshiko-pytorch-q8",
                        help="HF repo to look into (q8 = quantized 7B)")
    parser.add_argument("--lora-weight", type=str, default=None, help="Path to a local LoRA checkpoint.")
    parser.add_argument("--config-path", type=str, default=None, help="Path to a local config file.")
    parser.add_argument("--cfg-coef", type=float, default=1.0, help="CFG coefficient.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ssl", type=str, default=None,
                        help="Directory containing key.pem and cert.pem for https")
    args = parser.parse_args()

    seed_all(42424242)

    log("info", "retrieving checkpoint")
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(
        args.hf_repo, args.moshi_weight, args.mimi_weight, args.tokenizer,
        lora_weights=args.lora_weight, config_path=args.config_path,
    )
    log("info", "loading mimi")
    mimi = checkpoint_info.get_mimi(device=args.device)
    log("info", "mimi loaded")
    text_tokenizer = checkpoint_info.get_text_tokenizer()

    log("info", f"loading moshi in float32 (required by the q8 scales) on {args.device}")
    lm = checkpoint_info.get_moshi(device=args.device, dtype=torch.float32, fuse_lora=True)
    log("info", "moshi loaded")

    state = ServerState(checkpoint_info.model_type, mimi, text_tokenizer, lm,
                        args.cfg_coef, args.device, **checkpoint_info.lm_gen_config)
    log("info", "warming up the model")
    t0 = time.time()
    state.warmup()
    log("info", f"warmup done in {time.time() - t0:.1f}s")

    app = web.Application()
    app.router.add_get("/api/chat", state.handle_chat)
    static_path: None | str = None
    if args.static is None:
        log("info", "retrieving the static content (Web UI)")
        dist_tgz = Path(hf_hub_download("kyutai/moshi-artifacts", "dist.tgz"))
        dist = dist_tgz.parent / "dist"
        if not dist.exists():
            import tarfile

            with tarfile.open(dist_tgz, "r:gz") as tar:
                tar.extractall(path=dist_tgz.parent)
        static_path = str(dist)
    elif args.static != "none":
        static_path = args.static
    if static_path is not None:
        async def handle_root(_):
            return web.FileResponse(os.path.join(static_path, "index.html"))

        log("info", f"serving static content from {static_path}")
        app.router.add_get("/", handle_root)
        app.router.add_static("/", path=static_path, follow_symlinks=True, name="static")

    protocol = "http"
    ssl_context = None
    if args.ssl is not None:
        ssl_context = ssl.create_default_context(purpose=ssl.Purpose.CLIENT_AUTH)
        ssl_context.load_cert_chain(certfile=os.path.join(args.ssl, "cert.pem"),
                                    keyfile=os.path.join(args.ssl, "key.pem"))
        protocol = "https"

    log("info", f"Access the Web UI directly at {protocol}://{args.host}:{args.port}")
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context)


if __name__ == "__main__":
    with torch.no_grad():
        main()
