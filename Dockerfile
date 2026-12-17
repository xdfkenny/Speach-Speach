# Speach-Speach — Moshi model server on the GPU.
#
# Run the model inside Docker; your mic stays on the host —
#   • browser UI: http://localhost:8998/  (zero host installs), or
#   • host mic client: python main.py --pair zh-es --no-server

FROM pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime

WORKDIR /app

# ~8 GB model download, persisted between container runs.
ENV HF_HOME=/models
VOLUME /models

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py ./
COPY sts/ ./sts/

# Skip torch.compile/Triton JIT: the runtime image has no C compiler for
# triton codegen, and eager Mimi is good enough for a single-stream session.
ENV NO_TORCH_COMPILE=1

EXPOSE 8998

# 0.0.0.0 so the host can reach WebSocket + Web UI through the port map.
# server_fp32.py: loads the q8 model in float32 (its bitsandbytes scales must
# stay float32 — the stock bfloat16/float16 loads crash at warmup).
CMD python sts/server_fp32.py --host 0.0.0.0 --port 8998 --device cuda --hf-repo kyutai/moshiko-pytorch-q8
