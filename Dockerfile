FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GROUNDWORK_WORLD=/data/world
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY groundwork ./groundwork
COPY demo ./demo
RUN pip install ".[demo,redis,otel]"
VOLUME /data
EXPOSE 8000 8765
# The first start builds the demo world (offline, no API keys) and indexes it, then serves the API + console.
CMD ["sh", "-c", "[ -f $GROUNDWORK_WORLD/world.json ] || groundwork demo; exec groundwork serve --host 0.0.0.0 --port 8000"]
