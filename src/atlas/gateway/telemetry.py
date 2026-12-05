"""Prometheus metrics + OpenTelemetry tracing for the gateway."""

from __future__ import annotations

import logging
import os

from opentelemetry import trace
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

log = logging.getLogger("atlas.gateway")


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "atlas_gateway_requests_total", "Requests by outcome", ["team", "route", "provider", "status"], registry=r
        )
        self.attempts = Counter(
            "atlas_gateway_provider_attempts_total", "Upstream attempts", ["provider", "outcome"], registry=r
        )
        self.failovers = Counter(
            "atlas_gateway_failovers_total", "Failovers away from a provider", ["route", "from_provider"], registry=r
        )
        self.latency = Histogram(
            "atlas_gateway_upstream_latency_seconds",
            "Upstream latency",
            ["provider"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
            registry=r,
        )
        self.tokens = Counter("atlas_gateway_tokens_total", "Tokens", ["team", "provider", "kind"], registry=r)
        self.cost = Counter("atlas_gateway_cost_usd_total", "Spend in USD", ["team", "provider"], registry=r)
        self.budget_remaining = Gauge(
            "atlas_gateway_budget_remaining_usd", "Remaining monthly budget", ["team"], registry=r
        )
        self.rate_limited = Counter("atlas_gateway_rate_limited_total", "Rate-limited requests", ["team"], registry=r)
        self.circuit_open = Gauge(
            "atlas_gateway_circuit_open", "1 if the provider circuit is open", ["provider"], registry=r
        )


_tracing_ready = False


def setup_tracing(service_name: str) -> trace.Tracer:
    """Export spans over OTLP/HTTP if OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise no-op."""
    global _tracing_ready
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint and not _tracing_ready:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")))
            trace.set_tracer_provider(provider)
            _tracing_ready = True
            log.info("OpenTelemetry tracing -> %s", endpoint)
        except Exception as exc:  # pragma: no cover - exporter optional
            log.warning("tracing disabled: %s", exc)
    return trace.get_tracer(service_name)
