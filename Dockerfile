FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install ".[qdrant]"

RUN useradd --create-home atlas && mkdir -p /app/data && chown atlas /app/data
USER atlas
ENV ATLAS_GATEWAY_CONFIG=/app/config/gateway.yaml ATLAS_DATA_DIR=/app/data

EXPOSE 8080 8000
CMD ["atlas", "serve", "gateway"]
