# chart_derendering REFEREE image (the scorer sandbox: chart generation + scoring).
#
# Holds ALL ground truth — the chart generator, the table behind every image, the reference
# extractor and the scoring rule — and is isolated from the miner submission on a per-job
# network. Nothing a miner can read lives in this image.
#
# VENDORED gym_v1 from repo-root _shared/, same as the player. We do NOT `FROM
# apex-referee-base` (not published to any registry; would fail in release CI).
#
# Build (context = REPO ROOT, not this directory):
#   docker build -f competitions/chart_derendering/referee/Dockerfile \
#     -t apex-competition-chart-derendering-referee .
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# matplotlib is the generator; scipy is used for the optimal series assignment in scoring.
# All wheels, no system packages: the image builds with no apt layer at all.
RUN pip install --no-cache-dir \
      numpy==2.1.3 \
      matplotlib==3.9.2 \
      scipy==1.14.1

# Agg only — no display, and a writable font cache for uid 1000.
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mplconfig

COPY _shared/gym_v1/ /app/gym_v1/
COPY competitions/chart_derendering/referee/referee.py /app/referee.py

USER 1000

# Warm the font cache at build time so the first chart of a round is not the slow one.
RUN python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; \
    f,a = plt.subplots(); a.plot([0,1],[0,1]); f.savefig('/tmp/warm.png'); plt.close(f)"

# spec.referee runs /app/referee.py by convention.
CMD ["python", "/app/referee.py"]
