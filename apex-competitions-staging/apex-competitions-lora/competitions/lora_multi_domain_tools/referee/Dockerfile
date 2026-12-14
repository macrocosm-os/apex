# lora_multi_domain_tools REFEREE image (the scorer sandbox: task generation, grading, gates).
#
# Holds ALL ground truth — the generators, the correct answers, the general-capability
# control set and the scoring rule — and is isolated from the miner's adapter on a
# per-job network. Nothing a miner can read lives in this image.
#
# It carries NO model and NO GPU dependency: every generation happens in the player
# sandbox. That is why this image is a plain slim base while the player is a CUDA one.
#
# VENDORED gym_v1 from repo-root _shared/, same as the player. We do NOT
# `FROM apex-referee-base` (not published to any registry; would fail in release CI).
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/lora_multi_domain_tools/referee/Dockerfile \
#     -t apex-competition-lora-multi-domain-tools-referee .
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# lora_eval.policy is imported here for the round policy constants only; the referee
# re-checks the facts the player reports against them.
RUN pip install --no-cache-dir numpy==2.1.3

ENV PYTHONPATH=/app

COPY _shared/gym_v1/ /app/gym_v1/
COPY _shared/lora_eval/__init__.py /app/lora_eval/__init__.py
COPY _shared/lora_eval/policy.py /app/lora_eval/policy.py
COPY _shared/lora_eval/validation.py /app/lora_eval/validation.py
COPY _shared/lora_referee/ /app/lora_referee/
COPY competitions/lora_multi_domain_tools/referee/ /app/

USER 1000

# spec.referee runs /app/referee.py by convention.
CMD ["python", "/app/referee.py"]
