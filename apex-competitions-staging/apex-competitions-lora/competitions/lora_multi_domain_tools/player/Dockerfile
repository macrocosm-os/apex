# lora_multi_domain_tools PLAYER image — the frozen base model plus the miner's adapter, served over gym_v1.
#
# VENDORED gym_v1: we build FROM a CUDA-capable python base and COPY the repo-root
# _shared/gym_v1/ in. We do NOT `FROM apex-player-base` — that base image is not
# published to any registry and would fail in release CI.
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/lora_multi_domain_tools/player/Dockerfile \
#     -t apex-competition-lora-multi-domain-tools-player .
#
# The adapter is NOT baked in: the platform writes the miner's artifact to
# /app/adapter.pt at run time. The BASE MODEL is baked in, because the sandbox has no
# internet at evaluation time and the weights must already be on disk.
#
# This image is large (~10 GB: 8 GB of bf16 weights plus the torch runtime). That is
# inherent to a competition where the artifact is an adapter for a 4B model.
#
# BLOCKING BEFORE RELEASE: BASE_REVISION below is `main`, which is a moving target. It
# must be set to the base model's commit SHA before the first tagged build, or two
# builds of this image can disagree about what the base model is and every baseline on
# the board moves without anyone changing a line of code. The SHA is not filled in here
# because it was not fetched; fetch it and set it.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data /models && chown -R 1000:1000 /app /data /models
WORKDIR /app

# Pinned exactly. transformers for the model, safetensors for the adapter container,
# huggingface_hub only to fetch the weights at build time.
RUN pip install --no-cache-dir \
      transformers==4.46.3 \
      safetensors==0.4.5 \
      huggingface_hub==0.26.2 \
      accelerate==1.1.1

# The base model. See the BLOCKING note above about BASE_REVISION.
ARG BASE_MODEL=Qwen/Qwen3-4B
ARG BASE_REVISION=main
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_MODEL}', revision='${BASE_REVISION}', local_dir='/models/base', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])" \
    && chown -R 1000:1000 /models/base

ENV BASE_MODEL_DIR=/models/base \
    ADAPTER_PATH=/app/adapter.pt \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=/app

COPY _shared/gym_v1/ /app/gym_v1/
COPY _shared/lora_eval/ /app/lora_eval/
COPY competitions/lora_multi_domain_tools/player/launch.py /app/launch.py

USER 1000

# spec.entrypoints.evaluate.command is ["python", "/app/launch.py", "--port", "8000"].
CMD ["python", "/app/launch.py", "--port", "8000"]
