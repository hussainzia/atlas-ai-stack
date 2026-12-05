# Atlas Capstone 1: LLM Gateway with Fallback Routing

The Atlas LLM gateway is the proxy that every LLM request in Atlas runs through. It exposes an OpenAI-compatible API at /v1/chat/completions and /v1/embeddings, so any OpenAI client can use it by changing the base URL.

## Routes and provider failover

Clients ask for a route such as smart, fast or local instead of a specific model. Each route is an ordered fallback chain of provider and model pairs, for example Anthropic, then OpenAI, then Ollama, then an offline mock provider. The gateway tries each provider in order and fails over on timeouts, connection errors, HTTP 429 rate limits and 5xx server errors. A 400 bad request is the caller's fault, so the gateway does not fail over on it.

## Circuit breakers

Each provider has a circuit breaker. After several consecutive failures the circuit opens and the gateway skips that provider for a cooldown period, so a dead provider does not add latency to every request. After the cooldown, one trial request is allowed in a half-open state. A success closes the circuit and a failure opens it again.

## Per-team budgets and rate limits

Each team has its own API key, monthly budget in USD, allowed routes and rate limit. Rate limiting uses a token bucket stored in Redis and updated atomically by a Lua script, so limits hold across many gateway replicas. Spend is computed from token usage and a pricing table. A team that exhausts its budget gets HTTP 402, and a team over its rate limit gets HTTP 429 with a Retry-After header.

## Observability

The gateway exports Prometheus metrics for requests, failovers, upstream latency, tokens, cost, remaining budget, rate-limited requests and circuit state, and Grafana visualizes them. OpenTelemetry spans are exported over OTLP to Jaeger, so you can trace a single request across failover attempts.

## Chaos testing

When chaos mode is allowed, the X-Atlas-Chaos header forces named providers to fail. This lets you watch failover happen live in the dashboards. Disable it in production.
