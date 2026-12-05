import os

import pytest

os.environ.setdefault("ATLAS_ALLOW_CHAOS", "true")
for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "REDIS_URL", "OLLAMA_ENABLED", "OTEL_EXPORTER_OTLP_ENDPOINT"):
    os.environ.pop(var, None)


@pytest.fixture
def gateway_config():
    from atlas.gateway.config import load_config

    return load_config()


@pytest.fixture
def gateway_client(gateway_config):
    from fastapi.testclient import TestClient

    from atlas.gateway.app import create_app

    with TestClient(create_app(gateway_config)) as client:
        yield client


MENTOR = {"Authorization": "Bearer atlas-mentor-dev-key"}
INTERNS = {"Authorization": "Bearer atlas-interns-dev-key"}
