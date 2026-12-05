from __future__ import annotations

from typing import Protocol

from atlas.common.text import hash_embed


class Embedder(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Local, deterministic, zero-cost. The default so everything runs offline."""

    name = "hash-384"

    def __init__(self, dim: int = 384):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t, self.dim) for t in texts]


class GatewayEmbedder:
    """Embeds through the LLM gateway, so embedding spend counts against the team budget.

    Vectors from different models are not comparable. If the gateway fails over
    to a different embedding provider than the one the index was built with,
    we refuse instead of silently corrupting retrieval.
    """

    def __init__(self, gateway, route: str = "default"):
        self.gateway = gateway
        self.route = route
        self.name = f"gateway:{route}"
        self.pinned: str | None = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors, meta = await self.gateway.embed(texts, route=self.route)
        model = f"{meta.get('provider')}:{meta.get('model')}"
        if self.pinned is None:
            self.pinned = model
        elif model != self.pinned:
            raise RuntimeError(
                f"embedding model changed from {self.pinned} to {model} (gateway failover); "
                "re-index or pin a single embedding provider"
            )
        return vectors
