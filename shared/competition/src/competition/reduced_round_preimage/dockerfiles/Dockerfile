FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY competition/reduced_round_preimage/dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build context is shared/competition/src, so the competition package keeps the import
# path the referee uses: `competition.reduced_round_preimage`. openkit comes along
# because the challenge imports it; nothing else in the tree is needed.
COPY competition/__init__.py /app/competition/__init__.py
COPY competition/openkit/ /app/competition/openkit/
COPY competition/reduced_round_preimage/ /app/competition/reduced_round_preimage/

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.reduced_round_preimage.tests.test_challenge"]
