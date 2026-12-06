"""Load test the LLM gateway.

    export ATLAS_LOADTEST_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
    atlas serve gateway --port 8080                       # terminal 1 (same env)
    python scripts/loadtest.py --users 50 --seconds 30    # terminal 2 (same env)

It uses the `loadtest` team, which only exists while ATLAS_LOADTEST_KEY is set and is routed to the `local`
route (Ollama, falling back to the offline mock). That measures the gateway itself (auth, rate limits,
routing, metrics) without spending money on a paid provider. Point --model at `smart` to include a real
upstream, and expect cost.

Exits 1 if more than 1% of requests fail or p95 latency is over --max-p95-ms. 429s are reported
separately: they mean the rate limiter is doing its job, not that the gateway is broken.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

import httpx


async def run_load(client: httpx.AsyncClient, users: int = 20, seconds: float = 10, model: str = "local",
                   max_error_rate: float = 0.01, max_p95_ms: float = 250) -> dict:
    lat: list[float] = []
    ok = errors = limited = 0
    stop = time.perf_counter() + seconds

    async def user(i: int) -> None:
        nonlocal ok, errors, limited
        n = 0
        while time.perf_counter() < stop:
            n += 1
            body = {"model": model, "messages": [{"role": "user", "content": f"user {i} request {n}: hello"}],
                    "max_tokens": 32}
            t0 = time.perf_counter()
            try:
                r = await client.post("/v1/chat/completions", json=body)
                if r.status_code == 429:
                    limited += 1
                elif r.status_code < 400:
                    ok += 1
                else:
                    errors += 1
            except httpx.HTTPError:
                errors += 1
            lat.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    await asyncio.gather(*(user(i) for i in range(users)))
    elapsed = time.perf_counter() - t0
    lat.sort()

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p / 100 * len(lat)))] if lat else 0.0

    total = ok + errors + limited
    res = {"requests": total, "rps": round(total / elapsed, 1), "rate_limited": limited,
           "error_rate": errors / total if total else 1.0,
           "p50_ms": round(pct(50), 1), "p95_ms": round(pct(95), 1), "p99_ms": round(pct(99), 1)}
    res["passed"] = ok > 0 and res["error_rate"] <= max_error_rate and res["p95_ms"] <= max_p95_ms
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default=os.environ.get("ATLAS_LOADTEST_KEY", ""))
    ap.add_argument("--model", default="local")
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--max-p95-ms", type=float, default=250)
    a = ap.parse_args()
    if not a.key:
        sys.exit("Set ATLAS_LOADTEST_KEY (for this script and the gateway) or pass --key.")

    async def go():
        async with httpx.AsyncClient(base_url=a.url, headers={"Authorization": f"Bearer {a.key}"}, timeout=30,
                                     limits=httpx.Limits(max_connections=a.users * 2)) as c:
            return await run_load(c, a.users, a.seconds, a.model, a.max_error_rate, a.max_p95_ms)

    r = asyncio.run(go())
    print(f"requests {r['requests']} · {r['rps']} req/s · errors {r['error_rate'] * 100:.2f}% · "
          f"rate-limited {r['rate_limited']}")
    print(f"latency  p50 {r['p50_ms']} ms · p95 {r['p95_ms']} ms · p99 {r['p99_ms']} ms")
    print("PASS" if r["passed"] else f"FAIL (limits: errors <= {a.max_error_rate * 100}%, p95 <= {a.max_p95_ms} ms)")
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
