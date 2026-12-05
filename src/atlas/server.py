"""Mentor API + web console. Hosts the RAG pipeline and the Mentor agent.

ATLAS_GATEWAY_URL=embedded runs the gateway in-process (one command, zero infra).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from atlas.mentor.agent import MentorAgent
from atlas.mentor.catalog import load_repos, readme_documents, seed_documents
from atlas.mentor.roadmap import build_roadmap
from atlas.rag.chunking import Document
from atlas.rag.gateway_client import GatewayClient, GatewayError
from atlas.rag.pipeline import RAGPipeline

log = logging.getLogger("atlas.server")
WEB_DIR = Path(__file__).resolve().parent / "web"


class MentorBody(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    chaos: str | None = None


class QueryBody(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)
    strict: bool | None = None
    route: str | None = None


class IngestDoc(BaseModel):
    title: str
    text: str
    url: str = ""
    id: str | None = None


class IngestBody(BaseModel):
    documents: list[IngestDoc]


def make_gateway_client() -> GatewayClient:
    url = os.environ.get("ATLAS_GATEWAY_URL", "embedded")
    if url == "embedded":
        from atlas.gateway.app import create_app

        return GatewayClient.in_process(create_app(), os.environ.get("ATLAS_GATEWAY_KEY", "atlas-mentor-dev-key"))
    return GatewayClient(url)


def create_server(gateway: GatewayClient | None = None, *, load_readmes: bool = True) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        gw = gateway or make_gateway_client()
        pipeline = RAGPipeline.from_env(gw)
        repos = load_repos()
        docs = seed_documents(repos) + (readme_documents(repos) if load_readmes else [])
        stats = await pipeline.ingest(docs)
        log.info("indexed %s", stats)
        state.update(gateway=gw, pipeline=pipeline, agent=MentorAgent(pipeline, repos), repos=repos, index=stats)
        yield
        await gw.aclose()

    app = FastAPI(title="Atlas Mentor", version="0.1.0", lifespan=lifespan)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True, "index": state.get("index")}

    @app.get("/api/repos")
    async def repos() -> dict:
        return {"repos": [r.to_dict() for r in state["repos"]]}

    @app.post("/api/mentor")
    async def mentor(body: MentorBody) -> dict:
        try:
            return (await state["agent"].handle(body.message, chaos=body.chaos)).to_dict()
        except GatewayError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/query")
    async def query(body: QueryBody) -> dict:
        try:
            return await state["pipeline"].answer(body.question, top_k=body.top_k, strict=body.strict, route=body.route)
        except GatewayError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/ingest")
    async def ingest(body: IngestBody) -> dict:
        docs = [
            Document(d.id or f"user:{i}:{abs(hash(d.title))}", d.title, d.text, d.url, {"source": "user"})
            for i, d in enumerate(body.documents)
        ]
        stats = await state["pipeline"].ingest(docs)
        state["index"] = {**state["index"], "total_chunks": stats["total_chunks"]}
        return stats

    @app.get("/api/roadmap", response_model=None)
    async def roadmap(
        goal: str = "become an AI agent engineer", level: str = "beginner", weeks: int = 8,
        hours_per_week: float = 6, format: str = "json",
    ):
        rm = build_roadmap(goal, level, weeks, hours_per_week, state["repos"])
        return PlainTextResponse(rm.to_markdown()) if format == "md" else rm.to_dict()

    @app.get("/api/gateway")
    async def gateway_status() -> dict:
        gw: GatewayClient = state["gateway"]
        h = gw._headers(None)
        status = (await gw.http.get("/status", headers=h)).json()
        usage = (await gw.http.get("/v1/usage", headers=h)).json()
        return {"status": status, "usage": usage}

    return app

