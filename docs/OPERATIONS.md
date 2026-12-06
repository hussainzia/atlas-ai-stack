# Operations runbook

How to run Atlas safely, know when it's unhealthy, and recover when something breaks.

## Before you add a real provider key

The defaults are for a laptop demo. Once `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set, a leaked or default team key spends your money.

1. Give every team its own key in `.env`: `python -c "import secrets; print(secrets.token_urlsafe(24))"`.
2. Set `ATLAS_ALLOW_CHAOS=false`.
3. Set `ATLAS_ENV=production`. The gateway then **refuses to start** while a team still uses a `*-dev-key`, a key shorter than 16 characters or chaos mode. Without it, the gateway logs `UNSAFE with paid providers` at startup.
4. Keep the ports on `127.0.0.1` (as in `docker-compose.yml`). To serve other machines, put a reverse proxy with HTTPS in front (Caddy, nginx, Cloudflare Tunnel) and expose only the gateway, never Redis, Qdrant, Prometheus or Grafana.
5. Set each team's `monthly_budget_usd` in `config/gateway.yaml` to an amount you can afford to lose. Also set a spending limit in each provider's own console as a second line of defence.

## Monitoring

| What | Where |
|---|---|
| Dashboards | Grafana, <http://localhost:3000> |
| Alerts | Prometheus, <http://localhost:9090/alerts> (rules in `infra/prometheus/alerts.yml`) |
| Traces | Jaeger, <http://localhost:16686> |
| Raw metrics | <http://localhost:8080/metrics> |

Prometheus shows the alerts but doesn't send them anywhere. To get a message on your phone, add Alertmanager with a Telegram, Slack or email receiver.

## Alerts and what to do

### Gateway down
`up{job="atlas-gateway"} == 0`
1. `docker compose ps` and `docker compose logs --tail 100 gateway`.
2. `RuntimeError: refusing to start with ATLAS_ENV=production` means a safety check failed. The message lists what to fix in `.env`.
3. Otherwise run `docker compose restart gateway`. If it keeps crashing, roll back (see [Rolling back a bad release](#rolling-back-a-bad-release)).

### Providers failing
`GatewayUpstreamFailures`, `ProviderCircuitOpen` or `UpstreamSlow`
1. Check the provider's status page.
2. `curl -H "Authorization: Bearer $ATLAS_MENTOR_KEY" localhost:8080/status` shows the state of each circuit.
3. Failover is automatic. To stop sending traffic to a provider, move it lower in its route in `config/gateway.yaml` and restart the gateway.
4. A `401` from the provider means the API key was revoked or has run out of credit.

### Budget
`TeamBudgetLow`
- Check `GET /v1/usage` with that team's key. If the spend is unexpected, rotate the team's key (a leak is the usual cause), then raise the budget only if the usage is real.

### Rate limits
`RateLimitingSpike`
- One team is sending more requests than its limit allows. That's either a retry loop in a client, or the limit is too low for real use. Change `rate_limit` in `config/gateway.yaml`.

## Backups and recovery

| Data | Lives in | If lost |
|---|---|---|
| Team spend and rate-limit counters | Redis volume | Budgets reset to zero for the month, so spend isn't tracked |
| Vector index | Qdrant volume | The Mentor gives worse answers until you re-ingest |
| Ingested files | `data/` | They must be ingested again |
| Settings and keys | `.env`, `config/` | The gateway can't start |

```bash
make backup                                     # scripts/backup.sh → backups/atlas-<time>.tar.gz (keeps 7)
make restore FILE=backups/atlas-20261206-101500.tar.gz
```

- Backup pauses Redis and Qdrant for a few seconds so their files are consistent.
- The archive contains `.env`, so it holds secrets. It is created with `chmod 600`. Store a copy on another disk or a private cloud bucket, encrypted (`gpg -c`).
- Restore refuses archives with unsafe paths or missing parts, asks before replacing anything, and moves your current `data/` aside instead of deleting it. It doesn't overwrite your settings; it puts the backup's `config/` and `.env` in `restored-config/` for you to compare.
- Test a restore every few months on a spare machine. A backup you have never restored is only a hope.

To back up daily at 03:15, run `crontab -e` and add this line:
```
15 3 * * * cd /path/to/atlas-ai-stack && scripts/backup.sh >> backups/backup.log 2>&1
```

### Rolling back a bad release
```bash
git log --oneline -5                 # find the last good commit
git checkout <good-commit>
docker compose up -d --build
```
If the bad release changed data, restore the backup taken before it.

## Load testing

```bash
export ATLAS_LOADTEST_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
atlas serve gateway --port 8080 &       # same shell, so it sees the key
make loadtest                            # 20 users, 30 s
unset ATLAS_LOADTEST_KEY                 # the loadtest team disappears again
```

The `loadtest` team exists only while `ATLAS_LOADTEST_KEY` is set. It has a very high rate limit and uses the offline `local` route, so the test measures the gateway itself (auth, limits, routing, metrics) and costs nothing. It fails if more than 1% of requests error or p95 latency is above 250 ms. Run it before and after big changes and compare the numbers. Measured with a single gateway process on a small cloud machine: 20 users gave about 750 requests/s, p50 14 ms and p95 84 ms with no errors. 50 users gave about 600 requests/s with p95 245 ms, which is CPU-bound, so add replicas at that point.

## Scaling

- With `REDIS_URL` set, rate limits and budgets are shared, so you can run several gateway replicas behind a load balancer. Without Redis, each replica keeps its own counters and the limits stop being accurate.
- The gateway is async and mostly waits on providers. Add replicas when CPU stays high under load-test traffic, not before.
