FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The competition package is copied whole: the referee, the challenge and the shared
# openkit all live under `competition/`, and the submission is mounted at /workspace.
COPY competition/openkit/ /app/competition/openkit/
COPY competition/maximum_satisfiability/ /app/competition/maximum_satisfiability/
COPY competition/__init__.py /app/competition/__init__.py

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.maximum_satisfiability.harness", "audit"]
