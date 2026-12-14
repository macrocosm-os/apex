# cur_decomposition_heavy_tail PLAYER image (runs the miner submission as an isolated HTTP server).
#
# VENDORED gym_v1: we build FROM python:3.12-slim and COPY the repo-root _shared/gym_v1/
# in. We do NOT `FROM apex-player-base` -- that base image is not published to any
# registry and would fail in release CI. Vendoring is what every shipped competition
# does; sharing one vendored copy at repo root is the only difference from the
# single-competition template.
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/cur_decomposition_heavy_tail/player/Dockerfile \
#     -t apex-competition-cur-decomposition-heavy-tail-player .
#
# The submission is NOT baked in: the platform (and `apex-dev`) writes the miner's
# submission.py to /app/submission.py at run time.
FROM python:3.12-slim

# Match how the platform runs sandboxes: non-root uid 1000, /app + /data owned by it.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# Pinned exactly: miners write numpy-shaped solvers, so it must be present and
# reproducible. scipy is here because the obvious next step past the shipped baseline is
# a rank-revealing pivoted QR, and `scipy.linalg.qr(..., pivoting=True)` is the way to get
# one; shipping it means that hint costs a miner nothing. The referee image does not have
# it and does not need it.
RUN pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1

COPY _shared/gym_v1/ /app/gym_v1/
COPY competitions/cur_decomposition_heavy_tail/player/launch.py /app/launch.py

USER 1000

# spec.entrypoints.evaluate.command is ["python", "/app/launch.py", "--port", "8000"].
CMD ["python", "/app/launch.py", "--port", "8000"]
