"""FastAPI app: an OpenAI-compatible proxy in front of every LLM provider."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from atlas.gateway.config import GatewayConfig, Team, load_config, paid_providers, safety_problems
from atlas.gateway.limits import Limits, MemoryStore, RedisStore, retry_after_header
from atlas.gateway.providers import ChatRequest, ChatResult, EmbedResult, build_providers
from atlas.gateway.router import AllProvidersFailed, Router
from atlas.gateway.telemetry import Metrics, setup_tracing

log = logging.getLogger("atlas.gateway")


class Message(BaseModel):
    role: str
    content: str


class ChatBody(BaseModel):
    model: str = "smart"
    messages: list[Message]
    max_tokens: int = Field(default=512, ge=1, le=32_000)
    temperature: float = Field(default=0.2, ge=0, le=2)


class EmbedBody(BaseModel):
    model: str = "default"
    input: str | list[str]


def create_app(
    config: GatewayConfig | None = None,
    *,
    store: MemoryStore | RedisStore | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = config or load_config()
    problems = safety_problems(cfg)
    if problems and os.environ.get("ATLAS_ENV", "").lower() == "production":
        raise RuntimeError("refusing to start with ATLAS_ENV=production:\n  - " + "\n  - ".join(problems))
    if problems and paid_providers(cfg):
        for problem in problems:
            log.warning("UNSAFE with paid providers %s enabled: %s", paid_providers(cfg), problem)
    if store is None:
        store = RedisStore.from_url(cfg.redis_url) if cfg.redis_url else MemoryStore()
    metrics = Metrics()
    limits = Limits(store)
    tracer = setup_tracing("atlas-gateway")
    client = http_client or httpx.AsyncClient()
    providers = build_providers(cfg.providers, client)
    router = Router(providers, cfg.circuit_breaker, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for team in cfg.teams.values():
            metrics.budget_remaining.labels(team.name).set(team.monthly_budget_usd - await limits.spent(team.name))
        yield
        if http_client is None:
            await client.aclose()

    app = FastAPI(title="Atlas LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.state.config, app.state.router, app.state.metrics, app.state.limits = cfg, router, metrics, limits

    async def authenticate(
        authorization: str | None = Header(default=None), x_atlas_key: str | None = Header(default=None)
    ) -> Team:
        key = x_atlas_key or (authorization or "").removeprefix("Bearer ").strip()
        team = cfg.team_for_key(key)
        if team is None:
            raise HTTPException(401, "invalid or missing API key")
        return team

    async def admit(team: Team, route: str, routes: dict) -> None:
        if route not in routes:
            raise HTTPException(404, f"unknown route '{route}'. Known: {sorted(routes)}")
        if team.routes and route not in team.routes:
            raise HTTPException(403, f"team '{team.name}' may not use route '{route}'")
        spent = await limits.spent(team.name)
        if spent >= team.monthly_budget_usd:
            metrics.requests.labels(team.name, route, "-", "budget_exceeded").inc()
            raise HTTPException(402, f"monthly budget of ${team.monthly_budget_usd:.2f} exhausted (spent ${spent:.4f})")
        decision = await limits.check_rate(team.name, team.rate_limit.requests_per_minute, team.rate_limit.burst)
        if not decision.allowed:
            metrics.rate_limited.labels(team.name).inc()
            metrics.requests.labels(team.name, route, "-", "rate_limited").inc()
            raise HTTPException(
                429, "rate limit exceeded", headers={"Retry-After": retry_after_header(decision.retry_after)}
            )

    def chaos_set(header: str | None) -> set[str]:
        if not header or not cfg.allow_chaos:
            return set()
        return {p.strip() for p in header.split(",") if p.strip()}

    async def settle(team: Team, route: str, provider: str, model: str, p_tok: int, c_tok: int) -> dict[str, float]:
        cost = cfg.cost_usd(model, p_tok, c_tok)
        spent = await limits.record_spend(team.name, cost)
        metrics.tokens.labels(team.name, provider, "prompt").inc(p_tok)
        metrics.tokens.labels(team.name, provider, "completion").inc(c_tok)
        metrics.cost.labels(team.name, provider).inc(cost)
        metrics.budget_remaining.labels(team.name).set(team.monthly_budget_usd - spent)
        metrics.requests.labels(team.name, route, provider, "ok").inc()
        return {"cost_usd": round(cost, 6), "budget_remaining_usd": round(team.monthly_budget_usd - spent, 6)}

    def failure_response(team: Team, route: str, exc: AllProvidersFailed) -> JSONResponse:
        metrics.requests.labels(team.name, route, "-", "upstream_failed").inc()
        status = 502
        if exc.last_error and not exc.last_error.retryable and exc.last_error.status:
            status = exc.last_error.status
        return JSONResponse(
            status_code=status,
            content={
                "error": {"message": str(exc), "type": "upstream_failed"},
                "attempts": [a.__dict__ for a in exc.attempts],
            },
        )

    @app.post("/v1/chat/completions")
    async def chat(body: ChatBody, team: Team = Depends(authenticate), x_atlas_chaos: str | None = Header(default=None)):
        await admit(team, body.model, cfg.routes)
        req = ChatRequest([m.model_dump() for m in body.messages], body.max_tokens, body.temperature)
        request_id = f"atlas-{uuid.uuid4().hex[:16]}"
        started = time.perf_counter()
        with tracer.start_as_current_span(
            "gateway.chat", attributes={"atlas.team": team.name, "atlas.route": body.model}
        ):
            try:
                outcome = await router.run(
                    body.model, cfg.routes[body.model], lambda p, m: p.chat(m, req), chaos_set(x_atlas_chaos)
                )
            except AllProvidersFailed as exc:
                return failure_response(team, body.model, exc)
        res: ChatResult = outcome.result  # type: ignore[assignment]
        billing = await settle(team, body.model, res.provider, outcome.target.model, res.prompt_tokens, res.completion_tokens)
        return {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": res.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": res.content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            },
            "atlas": {
                "team": team.name,
                "route": body.model,
                "provider": res.provider,
                "failovers": sum(1 for a in outcome.attempts if a.outcome in ("error", "chaos")),
                "attempts": [a.__dict__ for a in outcome.attempts],
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                **billing,
            },
        }

    @app.post("/v1/embeddings")
    async def embeddings(body: EmbedBody, team: Team = Depends(authenticate), x_atlas_chaos: str | None = Header(default=None)):
        await admit(team, body.model, cfg.embedding_routes)
        texts = [body.input] if isinstance(body.input, str) else body.input
        try:
            outcome = await router.run(
                body.model, cfg.embedding_routes[body.model], lambda p, m: p.embed(m, texts), chaos_set(x_atlas_chaos)
            )
        except AllProvidersFailed as exc:
            return failure_response(team, body.model, exc)
        res: EmbedResult = outcome.result  # type: ignore[assignment]
        billing = await settle(team, body.model, res.provider, outcome.target.model, res.prompt_tokens, 0)
        return {
            "object": "list",
            "model": res.model,
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(res.vectors)],
            "usage": {"prompt_tokens": res.prompt_tokens, "total_tokens": res.prompt_tokens},
            "atlas": {"provider": res.provider, "attempts": [a.__dict__ for a in outcome.attempts], **billing},
        }

    @app.get("/v1/models")
    async def models(team: Team = Depends(authenticate)) -> dict[str, Any]:
        allowed = team.routes or list(cfg.routes)
        return {
            "object": "list",
            "data": [
                {"id": r, "object": "model", "owned_by": "atlas", "chain": [t.model_dump() for t in cfg.routes[r]]}
                for r in cfg.routes
                if r in allowed
            ],
        }

    @app.get("/v1/usage")
    async def usage(team: Team = Depends(authenticate)) -> dict[str, Any]:
        spent = await limits.spent(team.name)
        return {
            "team": team.name,
            "spent_usd": round(spent, 6),
            "monthly_budget_usd": team.monthly_budget_usd,
            "remaining_usd": round(team.monthly_budget_usd - spent, 6),
            "rate_limit": team.rate_limit.model_dump(),
        }

    @app.get("/status")
    async def status(_: Team = Depends(authenticate)) -> dict[str, Any]:
        return {"providers": router.status(), "routes": {k: [t.provider for t in v] for k, v in cfg.routes.items()}}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "store": type(store).__name__, "store_ok": await store.ping()}

    @app.get("/metrics")
    async def prom() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": exc.detail, "code": exc.status_code}},
            headers=exc.headers,
        )

    return app
