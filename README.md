# Atlas

Atlas is a small AI platform with three parts that run together:

1. An LLM gateway. Every LLM request goes through it. It enforces per-team budgets and rate limits and fails over between providers.
2. A RAG service. It combines dense vectors, BM25 and reranking for retrieval, then checks every citation in the answer against its source.
3. The Mentor, an agent that teaches AI agent engineering. Its knowledge base is 10 well-known GitHub repos, plus the docs for the code it runs on.

Ask the Mentor "how does the gateway handle failover?" and the question goes through the RAG pipeline, which calls the gateway. You can watch the failover happen in Grafana while it answers. The Mentor's roadmaps end with two capstones: rebuilding the gateway and the RAG pipeline in this repo.

Atlas runs with no API keys. A built-in mock provider gives extractive, cited answers, so the full pipeline, including citation checks, works offline and in CI. Add an Anthropic or OpenAI key, or turn on Ollama, and the same routes use real models.

```
$ pip install -e ".[dev]" && atlas demo

━━ 1 · LLM Gateway: failover under chaos ━━━━━━━━━━━━━━━━━━━━━━━
  ✘ anthropic  claude-sonnet-4-5      chaos
  ✘ openai     gpt-4o                 chaos
  ✔ ollama     llama3.1               ok
  → served by ollama after 2 failover(s), 0.7 ms

━━ 2 · Gateway: per-team rate limit (interns: burst 3) ━━━━━━━━━
  status codes: 200 200 200 429 429

━━ 3 · Hybrid RAG with verified citations ━━━━━━━━━━━━━━━━━━━━━━
  Q: Why does reciprocal rank fusion work well for hybrid search?
  A: The two ranked lists are merged with reciprocal rank fusion (RRF),
     which adds 1/(k + rank) for each list [1]. ...
     #1 Atlas Capstone 2: RAG Pipeline  dense=1 bm25=1 rerank=0.7829
  grounded 100%
```

## Architecture

```mermaid
flowchart LR
    UI[Mentor console<br/>browser] --> M
    CLI[atlas CLI] --> M
    subgraph Mentor service :8000
      M[Mentor agent<br/>router + tools] --> RAG[RAG pipeline]
      M --> RM[Roadmap planner]
      RAG --> HR[Hybrid retriever<br/>dense + BM25 + RRF + rerank]
      HR --> VS[(Qdrant / in-memory)]
      RAG --> CV[Citation verifier]
    end
    RAG -- /v1/chat/completions --> GW
    subgraph Gateway :8080
      GW[Auth, budgets, rate limits] --> R[Fallback router<br/>circuit breakers]
    end
    GW <--> Redis[(Redis<br/>token buckets, spend)]
    R --> A[Anthropic] & O[OpenAI] & L[Ollama] & K[Mock]
    GW -- metrics --> P[Prometheus] --> G[Grafana]
    GW -- OTLP traces --> J[Jaeger]
```

## Quick start

Offline, no Docker:

```bash
pip install -e ".[dev]"
atlas demo                 # scripted tour of all three parts
atlas serve all            # gateway + Mentor in one process -> http://localhost:8000
atlas ask "Which repo should I read first to learn agent design patterns?"
atlas roadmap --goal "production agents" --level intermediate --weeks 6 --hours 8
```

The full stack, with Redis, Qdrant, Prometheus, Grafana and Jaeger:

```bash
cp .env.example .env       # add keys if you have them
make up
make chaos                 # 50 requests with anthropic+openai forced down
```

| Service | URL |
|---|---|
| Mentor console | http://localhost:8000 |
| Gateway API docs | http://localhost:8080/docs |
| Grafana | http://localhost:3000 (dashboard "Atlas · LLM Gateway") |
| Jaeger | http://localhost:16686 |
| Prometheus | http://localhost:9090 |

For local models, run `docker compose --profile local up -d`, then `docker compose exec ollama ollama pull llama3.1`, and set `OLLAMA_ENABLED=true` in `.env`.

To index the live READMEs of all 10 repos as well as the bundled summaries, run `atlas ingest`. The Mentor picks them up on its next start.

## 1. LLM gateway

The code is in `src/atlas/gateway/` and the configuration is in `config/gateway.yaml`.

The gateway exposes an OpenAI-compatible API, so existing OpenAI clients work by changing the base URL:

```bash
curl localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer atlas-mentor-dev-key" \
  -H "X-Atlas-Chaos: anthropic" \
  -d '{"model": "smart", "messages": [{"role": "user", "content": "hi"}]}'
```

The `model` field names a route, not a model. A route is an ordered chain of provider and model pairs:

```yaml
routes:
  smart:
    - { provider: anthropic, model: claude-sonnet-4-5 }
    - { provider: openai,    model: gpt-4o }
    - { provider: ollama,    model: llama3.1 }
    - { provider: mock,      model: mock-smart }
```

How a request is handled:

- The API key maps to a team. Each team has a monthly budget, a set of allowed routes and a token-bucket rate limit.
- A Lua script in Redis updates the rate limit atomically, so the limit holds across replicas. Without Redis, the gateway uses an in-memory store.
- The router tries each provider in order. It fails over on timeouts, connection errors, 429s, 5xx responses and bad keys. It does not fail over on a 400, because a bad request will fail everywhere.
- Each provider has a circuit breaker. After 3 failures in a row, that provider is skipped for 30 seconds, then gets one trial request.
- Cost comes from the token usage each provider reports and the pricing table. A team over budget gets a 402. A team over its rate limit gets a 429 with a `Retry-After` header.
- Each response includes an `atlas` block listing every attempt, the provider that served it, the cost and the remaining budget.
- The `X-Atlas-Chaos` header forces named providers to fail, so you can test failover on demand. Turn it off in production with `ATLAS_ALLOW_CHAOS=false`.

Prometheus metrics: `atlas_gateway_requests_total`, `atlas_gateway_failovers_total`, `atlas_gateway_upstream_latency_seconds`, `atlas_gateway_tokens_total`, `atlas_gateway_cost_usd_total`, `atlas_gateway_budget_remaining_usd`, `atlas_gateway_rate_limited_total` and `atlas_gateway_circuit_open`. Grafana loads the dashboard automatically. If `OTEL_EXPORTER_OTLP_ENDPOINT` is set, each upstream attempt is also sent to Jaeger as an OpenTelemetry span.

## 2. RAG with hybrid search

The code is in `src/atlas/rag/`.

Chunking follows markdown headings. Chunks are about 160 words, overlap by one sentence and skip fenced code blocks. Each chunk is embedded with its title and heading path in front, so a short chunk such as "Best for: beginners" still carries the name of the repo it belongs to.

Retrieval runs dense search and BM25 side by side. BM25 matches exact strings like `smolagents`, `RRF` or an error code, which embeddings often miss. The two ranked lists are merged with reciprocal rank fusion, which uses only rank positions. Cosine similarity and BM25 scores are on different scales, so comparing them directly doesn't work. A reranker then reorders the top candidates. The default one has no dependencies. Set `ATLAS_RERANKER=cross-encoder` to use a cross-encoder instead.

The vector store is in memory by default, or Qdrant with `ATLAS_VECTOR_STORE=qdrant`. Embeddings come from a local hashing embedder or, with `ATLAS_EMBEDDER=gateway`, from the gateway's embedding route. If the gateway fails over to a different embedding model partway through, the embedder raises an error. Vectors from two different models are not comparable, and mixing them would quietly break retrieval.

After generation, every sentence is checked against the sources it cites. Each sentence gets one of four labels: `supported`, `unsupported`, `uncited` or `abstain`. A sentence that cites [3] for something source 3 never says is marked unsupported. The response reports a `grounded_ratio`, and `strict` mode removes unsupported sentences before returning the answer.

```bash
curl localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question": "What does the circuit breaker do?", "strict": true}'
curl localhost:8000/api/ingest -H 'Content-Type: application/json' \
  -d '{"documents": [{"title": "Runbook", "text": "...", "url": "https://..."}]}'
```

## 3. The Mentor agent

The code is in `src/atlas/mentor/`.

The Mentor picks a tool for each message with a regex router. Routing costs nothing and can never call a tool that doesn't exist, which leaves the LLM budget for answering. It has four tools:

| Intent | Example | What runs |
|---|---|---|
| ask | "What is metacognition in agents?" | RAG over the knowledge base |
| recommend | "Compare GenAI Agents vs Agents Towards Production" | ranks repos by goal and level, then asks RAG about the top pick |
| roadmap | "8 week plan, beginner, 6 hours per week" | builds a week-by-week plan within your time budget and ends with capstones |
| list | "list all repos" | the catalog |

Each reply includes a trace of the steps the agent took. The web console shows the trace next to the gateway's attempts, the retrieval ranks and the result of the citation check for each sentence.

### The 10 repos

| Repo | Level | What it is |
|---|---|---|
| [theunwindai/awesome-llm-apps](https://github.com/theunwindai/awesome-llm-apps) | intermediate | 100+ runnable agent and RAG apps |
| [microsoft/generative-ai-for-beginners](https://github.com/microsoft/generative-ai-for-beginners) | beginner | 21-lesson course on building generative AI apps |
| [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | advanced | LLM fundamentals, scientist and engineer tracks with notebooks |
| [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | beginner | Prompting techniques, from zero-shot to ReAct |
| [microsoft/ai-agents-for-beginners](https://github.com/microsoft/ai-agents-for-beginners) | beginner | Course on agent design patterns, through to production and security |
| [ashishpatel26/500-AI-...-Projects-with-code](https://github.com/ashishpatel26/500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code) | intermediate | Index of 500+ ML, CV and NLP projects |
| [huggingface/agents-course](https://github.com/huggingface/agents-course) | intermediate | smolagents, LlamaIndex and LangGraph, plus a benchmarked final project |
| [e2b-dev/awesome-ai-agents](https://github.com/e2b-dev/awesome-ai-agents) | intermediate | Catalog of open and closed agent projects |
| [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | intermediate | Agent tutorials as notebooks, from simple to multi-agent |
| [NirDiamant/agents-towards-production](https://github.com/NirDiamant/agents-towards-production) | advanced | Tutorials on deployment, memory, security, tracing and evaluation |

The summaries in `src/atlas/mentor/knowledge/` are written for Atlas, so the Mentor works offline. `atlas ingest` adds the current README of each repo. All credit for the material goes to the repo authors.

## Project layout

```
src/atlas/
  gateway/    app.py  router.py  providers.py  limits.py  telemetry.py  config.py
  rag/        pipeline.py  retrieval.py  bm25.py  chunking.py  citations.py  vectorstore.py  embeddings.py
  mentor/     agent.py  roadmap.py  catalog.py  repos.yaml  knowledge/*.md
  server.py   Mentor API and web console
  cli.py      atlas serve | ask | roadmap | ingest | demo
config/gateway.yaml
infra/        prometheus, grafana provisioning + dashboard
tests/        38 tests: gateway, RAG, Mentor, API
```

## Tests

```bash
pytest -q
```

The tests cover failover on chaos, 429 and 400 responses, circuit breaker states, the Redis Lua token bucket (with fakeredis) against the in-memory version, budget exhaustion, retrieval on both the in-memory store and Qdrant, the citation verifier catching a made-up citation, the time limits of the roadmap planner and every API endpoint, the production safety checks, the alert rules and an in-process load test. CI runs them on Python 3.11 to 3.13, runs a 30-second load test and builds the Docker image.

## Before you deploy

See **[docs/OPERATIONS.md](docs/OPERATIONS.md)**, which covers setup, alerts, backups and restores, rollbacks and load testing.

- Change the team keys in `.env`. The defaults are for development only.
- Set `ATLAS_ALLOW_CHAOS=false`.
- Set `ATLAS_ENV=production`. The gateway then refuses to start with default keys or chaos mode on.
- Run `make backup` regularly (Redis spend counters, the Qdrant index, `data/` and settings). `make restore FILE=…` restores one.
- Alerts are in `infra/prometheus/alerts.yml` and appear at <http://localhost:9090/alerts>.
- Run Redis if you have more than one gateway replica. The in-memory limiter counts per process.
- Model IDs change often. Update them in `config/gateway.yaml` or with the `ATLAS_*_MODEL` variables.

## License

MIT
