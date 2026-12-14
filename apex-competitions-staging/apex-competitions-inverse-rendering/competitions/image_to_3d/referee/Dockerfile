# image_to_3d REFEREE image (the scorer sandbox: scene generation, rendering + scoring).
#
# Holds ALL ground truth — the scene generator, the true scene behind every view, the
# held-out cameras, the renderer, the reference reconstruction and the scoring rule — and is
# isolated from the miner submission on a per-job network. Nothing a miner can read lives in
# this image.
#
# The renderer is ~200 lines of numpy (referee/render.py) rather than Blender, MuJoCo,
# pyrender or an OSMesa/EGL stack: there is no apt layer, no graphics driver, no display, and
# the same scene produces identical pixels on any host. See HANDOFF.md §6.
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/image_to_3d/referee/Dockerfile \
#     -t apex-competition-image-to-3d-referee .
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

RUN pip install --no-cache-dir \
      numpy==2.1.3 \
      pillow==11.0.0

COPY _shared/gym_v1/ /app/gym_v1/
COPY competitions/image_to_3d/referee/render.py /app/render.py
COPY competitions/image_to_3d/referee/referee.py /app/referee.py

USER 1000

# spec.referee runs /app/referee.py by convention.
CMD ["python", "/app/referee.py"]
