FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Build context is `shared/competition/src`, so every COPY path below is spelled the way
# the repository spells it and the import path `competition.squares_in_squares`
# survives into the image unchanged.
COPY competition/squares_in_squares/dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# openkit comes along because the challenge imports it; nothing else in the tree does.
COPY competition/__init__.py /app/competition/__init__.py
COPY competition/openkit/ /app/competition/openkit/
COPY competition/squares_in_squares/ /app/competition/squares_in_squares/

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.squares_in_squares.tests.test_challenge"]
