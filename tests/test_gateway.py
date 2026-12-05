import httpx
import pytest
from fastapi.testclient import TestClient

from atlas.gateway.app import create_app
from atlas.gateway.config import CircuitConfig, ProviderConfig, RouteTarget
from atlas.gateway.limits import Limits, MemoryStore, RedisStore
from atlas.gateway.providers import ChatRequest, ProviderError, build_providers
from atlas.gateway.router import AllProvidersFailed, CircuitBreaker, Router
from atlas.gateway.telemetry import Metrics
from tests.conftest import INTERNS, MENTOR


def chat(client, headers=MENTOR, model="smart", **extra):
    return client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "hello"}]},
        headers={**headers, **extra.pop("hdrs", {})},
    )


def test_rejects_missing_key(gateway_client):
    assert chat(gateway_client, headers={}).status_code == 401


def test_falls_back_to_mock_without_keys(gateway_client):
    r = chat(gateway_client)
    assert r.status_code == 200
    body = r.json()
    assert body["atlas"]["provider"] == "mock"
    outcomes = {a["provider"]: a["outcome"] for a in body["atlas"]["attempts"]}
    assert outcomes["anthropic"] == "skipped_unavailable"


def test_team_route_permissions(gateway_client):
    assert chat(gateway_client, headers=INTERNS, model="smart").status_code == 403
    assert chat(gateway_client, headers=INTERNS, model="nope").status_code == 404


def test_rate_limit_returns_429_with_retry_after(gateway_client):
    codes = [chat(gateway_client, headers=INTERNS, model="fast").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200]
    r = chat(gateway_client, headers=INTERNS, model="fast")
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_budget_exhaustion_returns_402(gateway_config):
    store = MemoryStore()
    app = create_app(gateway_config, store=store)
    with TestClient(app) as client:
        import asyncio

        asyncio.run(Limits(store).record_spend("mentor", 1000))
        r = chat(client)
        assert r.status_code == 402
        assert "budget" in r.json()["error"]["message"]


def test_chaos_header_forces_failover(gateway_config, monkeypatch):
    gateway_config.providers["openai"].api_key = "sk-test"
    gateway_config.providers["anthropic"].api_key = "sk-ant-test"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.openai.com"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [{"message": {"content": "hi from openai"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(create_app(gateway_config, http_client=client)) as tc:
        r = chat(tc, hdrs={"X-Atlas-Chaos": "anthropic"})
        body = r.json()
        assert r.status_code == 200
        assert body["atlas"]["provider"] == "openai"
        assert body["atlas"]["failovers"] == 1
        assert body["atlas"]["cost_usd"] == pytest.approx((1000 * 2.5 + 500 * 10) / 1e6)
        metrics = tc.get("/metrics").text
        assert 'atlas_gateway_failovers_total{from_provider="anthropic",route="smart"} 1.0' in metrics


def test_upstream_429_fails_over_and_400_does_not(gateway_config):
    gateway_config.providers["anthropic"].api_key = "k"
    gateway_config.providers["openai"].api_key = "k"
    mode = {"anthropic": 429}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.anthropic.com":
            return httpx.Response(mode["anthropic"], json={"error": "x"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(create_app(gateway_config, http_client=client)) as tc:
        assert chat(tc).json()["atlas"]["provider"] == "openai"
        mode["anthropic"] = 400
        r = chat(tc)
        assert r.status_code == 400  # bad request is the caller's fault: no failover


def test_circuit_breaker_opens_and_half_opens():
    now = [0.0]
    b = CircuitBreaker(CircuitConfig(failure_threshold=2, cooldown_seconds=10), clock=lambda: now[0])
    b.record_failure()
    assert b.allow()
    b.record_failure()
    assert b.state == "open" and not b.allow()
    now[0] = 11
    assert b.state == "half_open" and b.allow()
    b.record_failure()  # trial failed -> open again
    assert b.state == "open"
    now[0] = 30
    b.record_success()
    assert b.state == "closed"


async def test_router_skips_open_circuit():
    cfgs = {
        "a": ProviderConfig(name="a", type="mock"),
        "b": ProviderConfig(name="b", type="mock"),
    }
    providers = build_providers(cfgs)
    router = Router(providers, CircuitConfig(failure_threshold=1, cooldown_seconds=60), Metrics())
    chain = [RouteTarget(provider="a", model="m"), RouteTarget(provider="b", model="m")]
    calls = []

    async def call(p, model):
        calls.append(p.name)
        if p.name == "a":
            raise ProviderError("a", "down", status=503)
        return await p.chat(model, ChatRequest([{"role": "user", "content": "x"}]))

    await router.run("r", chain, call)
    out = await router.run("r", chain, call)
    assert calls == ["a", "b", "b"]
    assert out.attempts[0].outcome == "skipped_circuit_open"

    async def always_fail(p, model):
        raise ProviderError(p.name, "down", status=500)

    with pytest.raises(AllProvidersFailed):
        await router.run("r", [RouteTarget(provider="b", model="m")], always_fail)


async def test_redis_token_bucket_matches_memory():
    import fakeredis

    now = [1000.0]
    redis_store = RedisStore(fakeredis.FakeAsyncRedis(decode_responses=True), clock=lambda: now[0])
    mem_store = MemoryStore(clock=lambda: now[0])
    for store in (redis_store, mem_store):
        results = [(await store.take("k", rate_per_sec=1, burst=2)).allowed for _ in range(3)]
        assert results == [True, True, False]
    now[0] += 1.0
    assert (await redis_store.take("k", 1, 2)).allowed
    assert await redis_store.add_spend("s", 0.5) == pytest.approx(0.5)
    assert await redis_store.get_spend("s") == pytest.approx(0.5)


def test_embeddings_and_usage(gateway_client):
    r = gateway_client.post("/v1/embeddings", json={"input": ["a b", "c d"]}, headers=MENTOR)
    assert r.status_code == 200
    assert len(r.json()["data"]) == 2 and len(r.json()["data"][0]["embedding"]) == 384
    u = gateway_client.get("/v1/usage", headers=MENTOR).json()
    assert u["team"] == "mentor" and u["monthly_budget_usd"] == 25
    assert gateway_client.get("/health").json()["ok"]
