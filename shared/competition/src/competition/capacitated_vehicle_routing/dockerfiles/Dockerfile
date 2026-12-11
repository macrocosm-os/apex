FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Build context is `shared/competition/src`, so every COPY path below is spelled the way
# the repository spells it and the import path `competition.capacitated_vehicle_routing`
# survives into the image unchanged.
COPY competition/capacitated_vehicle_routing/dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# openkit comes along because the challenge imports it; nothing else in the tree does.
COPY competition/__init__.py /app/competition/__init__.py
COPY competition/openkit/ /app/competition/openkit/
COPY competition/capacitated_vehicle_routing/ /app/competition/capacitated_vehicle_routing/

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.capacitated_vehicle_routing.tests.test_challenge"]
