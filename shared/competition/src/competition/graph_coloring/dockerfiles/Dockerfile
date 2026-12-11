FROM python:3.12-slim

# Build context is `shared/competition/src`, so that the competition package and the
# openkit library it imports are both visible:
#   docker build -f competition/graph_coloring/dockerfiles/Dockerfile shared/competition/src

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY competition/graph_coloring/dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY competition/__init__.py /app/competition/__init__.py
COPY competition/openkit/ /app/competition/openkit/
COPY competition/graph_coloring/ /app/competition/graph_coloring/

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.graph_coloring.tests.test_challenge"]
