"""Fallback routing: walk a route's provider chain, skipping open circuits."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, TypeVar

from opentelemetry import trace

from atlas.gateway.config import CircuitConfig, RouteTarget
from atlas.gateway.providers import Provider, ProviderError
from atlas.gateway.telemetry import Metrics

T = TypeVar("T")


class CircuitBreaker:
    """Classic closed -> open -> half-open breaker, one per provider."""

    def __init__(self, cfg: CircuitConfig, clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.cfg.cooldown_seconds:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.cfg.failure_threshold:
            self.opened_at = self.clock()


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok | error | skipped_unavailable | skipped_circuit_open | chaos
    error: str | None = None
    latency_ms: float | None = None


@dataclass
class RouteOutcome:
    result: object
    target: RouteTarget
    attempts: list[Attempt] = field(default_factory=list)


class AllProvidersFailed(Exception):
    def __init__(self, route: str, attempts: list[Attempt], last_error: ProviderError | None):
        super().__init__(f"all providers failed for route '{route}'")
        self.route = route
        self.attempts = attempts
        self.last_error = last_error


class Router:
    def __init__(
        self,
        providers: dict[str, Provider],
        circuit_cfg: CircuitConfig,
        metrics: Metrics,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers = providers
        self.metrics = metrics
        self.clock = clock
        self.breakers = {name: CircuitBreaker(circuit_cfg, clock) for name in providers}
        self.tracer = trace.get_tracer("atlas.gateway.router")

    async def run(
        self,
        route: str,
        chain: list[RouteTarget],
        call: Callable[[Provider, str], Awaitable[T]],
        chaos: set[str] | None = None,
    ) -> RouteOutcome:
        chaos = chaos or set()
        attempts: list[Attempt] = []
        last_error: ProviderError | None = None

        for i, target in enumerate(chain):
            provider = self.providers.get(target.provider)
            breaker = self.breakers.get(target.provider)
            if provider is None or not provider.available:
                attempts.append(Attempt(target.provider, target.model, "skipped_unavailable"))
                continue
            if breaker and not breaker.allow():
                attempts.append(Attempt(target.provider, target.model, "skipped_circuit_open"))
                self.metrics.attempts.labels(target.provider, "circuit_open").inc()
                continue

            with self.tracer.start_as_current_span(
                "llm.upstream", attributes={"llm.provider": target.provider, "llm.model": target.model, "atlas.route": route}
            ) as span:
                started = self.clock()
                try:
                    if target.provider in chaos:
                        raise ProviderError(target.provider, "chaos: injected failure (X-Atlas-Chaos)", status=503)
                    result = await call(provider, target.model)
                except ProviderError as err:
                    elapsed = self.clock() - started
                    last_error = err
                    outcome = "chaos" if target.provider in chaos else "error"
                    attempts.append(Attempt(target.provider, target.model, outcome, str(err), elapsed * 1000))
                    self.metrics.attempts.labels(target.provider, "error").inc()
                    self.metrics.latency.labels(target.provider).observe(elapsed)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(err)))
                    if breaker:
                        breaker.record_failure()
                        self._export_breaker(target.provider)
                    if not err.retryable:
                        raise AllProvidersFailed(route, attempts, err) from err
                    if i < len(chain) - 1:
                        self.metrics.failovers.labels(route, target.provider).inc()
                    continue

                elapsed = self.clock() - started
                attempts.append(Attempt(target.provider, target.model, "ok", latency_ms=elapsed * 1000))
                self.metrics.attempts.labels(target.provider, "ok").inc()
                self.metrics.latency.labels(target.provider).observe(elapsed)
                if breaker:
                    breaker.record_success()
                    self._export_breaker(target.provider)
                return RouteOutcome(result, target, attempts)

        raise AllProvidersFailed(route, attempts, last_error)

    def _export_breaker(self, name: str) -> None:
        self.metrics.circuit_open.labels(name).set(1 if self.breakers[name].state == "open" else 0)

    def status(self) -> dict[str, dict]:
        return {
            name: {
                "available": p.available,
                "circuit": self.breakers[name].state,
                "consecutive_failures": self.breakers[name].failures,
            }
            for name, p in self.providers.items()
        }
