# discrete_log_smooth PLAYER image (runs the miner submission as an isolated HTTP server).
#
# This image contains NO group arithmetic. The modulus, the generator's residue, the secret
# logarithm and the operation counter all live in the REFEREE image; this sandbox can only
# ask for operations over the gym_v1 wire. That separation is the competition's whole
# security model — see the referee image.
#
# VENDORED gym_v1: we build FROM python:3.12-slim and COPY the repo-root _shared/gym_v1/ in.
# We do NOT `FROM apex-player-base` — that base image is not published to any registry and
# would fail in release CI.
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/discrete_log_smooth/player/Dockerfile \
#     -t apex-competition-discrete-log-smooth-player .
#
# The submission is NOT baked in: the platform (and `apex-dev`) writes the miner's
# submission.py to /app/submission.py at run time.
FROM python:3.12-slim

# Match how the platform runs sandboxes: non-root uid 1000, /app + /data owned by it.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# Pinned exactly. The shipped baseline needs only the standard library; numpy is here
# because submissions routinely want it for table and walk bookkeeping.
RUN pip install --no-cache-dir numpy==2.1.3

COPY _shared/gym_v1/ /app/gym_v1/
COPY competitions/discrete_log_smooth/player/launch.py /app/launch.py

USER 1000

# spec.entrypoints.evaluate.command is ["python", "/app/launch.py", "--port", "8000"].
CMD ["python", "/app/launch.py", "--port", "8000"]
