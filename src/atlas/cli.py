"""`atlas` command line: serve, ask, roadmap, ingest, demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

C = {"b": "\033[1m", "d": "\033[2m", "g": "\033[32m", "y": "\033[33m", "r": "\033[31m", "c": "\033[36m", "x": "\033[0m"}
if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
    C = {k: "" for k in C}


def _h(title: str) -> None:
    print(f"\n{C['b']}{C['c']}━━ {title} {'━' * max(0, 60 - len(title))}{C['x']}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    if args.service == "gateway":
        uvicorn.run("atlas.gateway.app:create_app", factory=True, host=args.host, port=args.port or 8080)
    else:
        if args.service == "all":
            os.environ["ATLAS_GATEWAY_URL"] = "embedded"
        uvicorn.run("atlas.server:create_server", factory=True, host=args.host, port=args.port or 8000)


async def _mentor():
    from atlas.mentor.agent import MentorAgent
    from atlas.mentor.catalog import load_repos, readme_documents, seed_documents
    from atlas.rag.pipeline import RAGPipeline
    from atlas.server import make_gateway_client

    gw = make_gateway_client()
    pipeline = RAGPipeline.from_env(gw)
    repos = load_repos()
    await pipeline.ingest(seed_documents(repos) + readme_documents(repos))
    return MentorAgent(pipeline, repos), gw


def _print_reply(reply: dict) -> None:
    print(reply["answer"])
    data = reply.get("data", {})
    if data.get("citations"):
        print(f"\n{C['d']}Sources:{C['x']}")
        for c in data["citations"]:
            print(f"  [{c['n']}] {c['title']} › {c['section'] or '-'}  {C['d']}{c['url']}{C['x']}")
    if v := data.get("verification"):
        color = C["g"] if v["grounded_ratio"] >= 0.8 else C["y"]
        print(f"{color}grounded: {v['grounded_ratio']:.0%} ({v['supported']} supported, {v['unsupported']} unsupported){C['x']}")
    trace = " → ".join(f"{s['tool']}[{s['output_summary']}]" for s in reply["steps"])
    print(f"{C['d']}trace: {trace}{C['x']}")


async def cmd_ask(args: argparse.Namespace) -> None:
    agent, gw = await _mentor()
    try:
        reply = (await agent.handle(" ".join(args.message), chaos=args.chaos)).to_dict()
        print(json.dumps(reply, indent=2, default=str) if args.json else "", end="")
        if not args.json:
            _print_reply(reply)
    finally:
        await gw.aclose()


def cmd_roadmap(args: argparse.Namespace) -> None:
    from atlas.mentor.roadmap import build_roadmap

    rm = build_roadmap(args.goal, args.level, args.weeks, args.hours)
    print(json.dumps(rm.to_dict(), indent=2) if args.json else rm.to_markdown())


def cmd_ingest(args: argparse.Namespace) -> None:
    from atlas.mentor.catalog import README_DIR, fetch_readmes

    results = asyncio.run(fetch_readmes())
    for rid, status in results.items():
        print(f"  {rid:32s} {status}")
    print(f"saved to {README_DIR}. The Mentor indexes them on next start.")


async def cmd_demo(_: argparse.Namespace) -> None:
    from atlas.gateway.app import create_app
    from atlas.mentor.agent import MentorAgent
    from atlas.mentor.catalog import load_repos, seed_documents
    from atlas.rag.gateway_client import GatewayClient
    from atlas.rag.pipeline import RAGPipeline

    from atlas.gateway.config import ProviderConfig, load_config

    os.environ.setdefault("ATLAS_ALLOW_CHAOS", "true")
    cfg = load_config()
    simulated = []
    for name in ("anthropic", "openai", "ollama"):
        p = cfg.providers[name]
        if not (p.enabled and (p.api_key or p.type == "ollama")):
            cfg.providers[name] = ProviderConfig(name=name, type="mock")  # stand-in so the demo shows a real chain
            simulated.append(name)
    app = create_app(cfg)
    gw = GatewayClient.in_process(app)

    _h("1 · LLM Gateway: failover under chaos")
    if simulated:
        print(f"{C['d']}(no keys for {', '.join(simulated)}: using offline stand-ins){C['x']}")
    print(f"{C['d']}Forcing anthropic + openai to fail with X-Atlas-Chaos…{C['x']}")
    _, meta = await gw.chat([{"role": "user", "content": "ping"}], route="smart", chaos="anthropic,openai")
    for a in meta["attempts"]:
        mark = {"ok": f"{C['g']}✔", "chaos": f"{C['r']}✘", "error": f"{C['r']}✘"}.get(a["outcome"], f"{C['d']}–")
        print(f"  {mark} {a['provider']:10s} {a['model']:22s} {a['outcome']}{C['x']}")
    print(f"  → served by {C['b']}{meta['provider']}{C['x']} after {meta['failovers']} failover(s), {meta['latency_ms']} ms")

    _h("2 · Gateway: per-team rate limit (interns: burst 3)")
    interns = GatewayClient.in_process(app, "atlas-interns-dev-key")
    codes = []
    for _ in range(5):
        r = await interns.http.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            headers=interns._headers(None),
        )
        codes.append(r.status_code)
    print("  status codes:", " ".join(f"{C['g'] if c == 200 else C['r']}{c}{C['x']}" for c in codes))

    _h("3 · Hybrid RAG with verified citations")
    pipeline = RAGPipeline.from_env(gw)
    stats = await pipeline.ingest(seed_documents())
    print(f"{C['d']}indexed {stats['documents']} docs → {stats['chunks']} chunks{C['x']}")
    q = "Why does reciprocal rank fusion work well for hybrid search?"
    print(f"  Q: {q}")
    res = await pipeline.answer(q)
    print(f"  A: {res['answer']}")
    for r in res["retrieval"][:3]:
        print(f"     {C['d']}#{r['n']} {r['title'][:40]:40s} dense={r['dense_rank']} bm25={r['bm25_rank']} rerank={r.get('rerank')}{C['x']}")
    v = res["verification"]
    prov = res["gateway"]["provider"]
    print(f"  {C['g']}grounded {v['grounded_ratio']:.0%}{C['x']} · provider {prov}{' (offline stand-in)' if prov in simulated else ''}")

    _h("4 · Mentor agent")
    agent = MentorAgent(pipeline, load_repos())
    for msg in ["Which course should I take to learn agent design patterns as a beginner?",
                "Give me a 4 week plan for production agents, intermediate, 8 hours per week"]:
        print(f"\n{C['b']}you ›{C['x']} {msg}\n")
        _print_reply((await agent.handle(msg)).to_dict())

    await interns.aclose()
    await gw.aclose()
    print(f"\n{C['g']}Done.{C['x']} Next: `docker compose up` for Redis, Qdrant, Prometheus, Grafana and Jaeger.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="atlas", description="Atlas AI stack: gateway, hybrid RAG, Mentor agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run a service")
    s.add_argument("service", choices=["gateway", "mentor", "all"])
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int)

    a = sub.add_parser("ask", help="ask the Mentor anything")
    a.add_argument("message", nargs="+")
    a.add_argument("--chaos", help="comma-separated providers to fail (demo)")
    a.add_argument("--json", action="store_true")

    r = sub.add_parser("roadmap", help="build a learning roadmap")
    r.add_argument("--goal", default="become an AI agent engineer")
    r.add_argument("--level", default="beginner", choices=["beginner", "intermediate", "advanced"])
    r.add_argument("--weeks", type=int, default=8)
    r.add_argument("--hours", type=float, default=6, help="hours per week")
    r.add_argument("--json", action="store_true")

    sub.add_parser("ingest", help="download live READMEs of the 10 repos")
    sub.add_parser("demo", help="offline end-to-end tour")

    args = p.parse_args(argv)
    if args.cmd == "serve":
        cmd_serve(args)
    elif args.cmd == "ask":
        asyncio.run(cmd_ask(args))
    elif args.cmd == "roadmap":
        cmd_roadmap(args)
    elif args.cmd == "ingest":
        cmd_ingest(args)
    elif args.cmd == "demo":
        asyncio.run(cmd_demo(args))


if __name__ == "__main__":
    main()
