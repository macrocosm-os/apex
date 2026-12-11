FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY dockerfiles/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The competition package and the shared openkit it builds on. Paths mirror the
# repository layout so `python -m competition.error_correcting_codes.harness` works unchanged.
COPY openkit/ /app/competition/openkit/
COPY error_correcting_codes/ /app/competition/error_correcting_codes/
RUN touch /app/competition/__init__.py

ENV PYTHONPATH=/app:/workspace

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

ENTRYPOINT ["sh", "-c", "exec \"$@\"", "--"]
CMD ["python", "-m", "competition.error_correcting_codes.tests.test_challenge"]
