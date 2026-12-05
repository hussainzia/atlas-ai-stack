"""Tiny client for the Atlas gateway. Every LLM call in RAG and Mentor goes through it."""

from __future__ import annotations

import os

import httpx


class GatewayError(RuntimeError):
    pass


class GatewayClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 120,
    ):
        self.base_url = (base_url or os.environ.get("ATLAS_GATEWAY_URL", "http://localhost:8080")).rstrip("/")
        self.api_key = api_key or os.environ.get("ATLAS_GATEWAY_KEY", "atlas-mentor-dev-key")
        self.http = httpx.AsyncClient(base_url=self.base_url, transport=transport, timeout=timeout)

    @classmethod
    def in_process(cls, app, api_key: str = "atlas-mentor-dev-key") -> "GatewayClient":
        """Talk to a gateway FastAPI app without a network hop (tests, demos)."""
        return cls("http://gateway", api_key, transport=httpx.ASGITransport(app=app))

    def _headers(self, chaos: str | None) -> dict:
        h = {"Authorization": f"Bearer {self.api_key}"}
        if chaos:
            h["X-Atlas-Chaos"] = chaos
        return h

    async def chat(
        self,
        messages: list[dict],
        route: str = "smart",
        max_tokens: int = 700,
        temperature: float = 0.1,
        chaos: str | None = None,
    ) -> tuple[str, dict]:
        r = await self.http.post(
            "/v1/chat/completions",
            json={"model": route, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            headers=self._headers(chaos),
        )
        data = r.json()
        if r.status_code != 200:
            raise GatewayError(f"gateway {r.status_code}: {data.get('error', data)}")
        return data["choices"][0]["message"]["content"], data.get("atlas", {})

    async def embed(self, texts: list[str], route: str = "default") -> tuple[list[list[float]], dict]:
        r = await self.http.post("/v1/embeddings", json={"model": route, "input": texts}, headers=self._headers(None))
        data = r.json()
        if r.status_code != 200:
            raise GatewayError(f"gateway {r.status_code}: {data.get('error', data)}")
        meta = dict(data.get("atlas", {}))
        meta["model"] = data.get("model")
        return [d["embedding"] for d in data["data"]], meta

    async def aclose(self) -> None:
        await self.http.aclose()
