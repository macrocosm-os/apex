# error_correcting_codes REFEREE image (the scorer sandbox: instance generation + scoring).
#
# Holds ALL ground truth -- the instance generator, the reference solver and the scoring
# rule -- and is isolated from the miner submission on a per-job network. Nothing a miner
# can read lives in this image.
#
# VENDORED gym_v1 from repo-root _shared/, same as the player. We do NOT
# `FROM apex-referee-base` (not published to any registry; would fail in release CI).
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/error_correcting_codes/referee/Dockerfile \
#     -t apex-competition-error-correcting-codes-referee .
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

RUN pip install --no-cache-dir numpy==2.1.3

COPY _shared/gym_v1/ /app/gym_v1/
COPY competitions/error_correcting_codes/referee/goodcodes.py /app/goodcodes.py
COPY competitions/error_correcting_codes/referee/referee.py /app/referee.py

USER 1000

# spec.referee runs /app/referee.py by convention.
CMD ["python", "/app/referee.py"]
