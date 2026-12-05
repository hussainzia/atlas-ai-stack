"""Vector stores: in-memory (numpy) and Qdrant. Swap via ATLAS_VECTOR_STORE."""

from __future__ import annotations

import uuid
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.index: dict[str, int] = {}
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.where(norms == 0, 1, norms)
        if self.matrix.size == 0:
            self.matrix = np.zeros((0, arr.shape[1]), dtype=np.float32)
        new_rows = []
        for cid, vec in zip(ids, arr):
            if cid in self.index:
                self.matrix[self.index[cid]] = vec
            else:
                self.index[cid] = len(self.ids) + len(new_rows)
                new_rows.append(vec)
                self.ids.append(cid)
        if new_rows:
            self.matrix = np.vstack([self.matrix, np.stack(new_rows)])

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1)
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self.ids)


class QdrantVectorStore:
    """Qdrant-backed store. url=None uses Qdrant's embedded in-memory mode."""

    NAMESPACE = uuid.UUID("6f1d0f2a-9a8e-4d47-9b8e-0a71a5a7c0de")

    def __init__(self, collection: str = "atlas", url: str | None = None, dim: int | None = None):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url) if url else QdrantClient(location=":memory:")
        self.collection = collection
        self.dim = dim

    def _ensure(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        self.dim = dim

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        from qdrant_client.models import PointStruct

        if not ids:
            return
        self._ensure(len(vectors[0]))
        points = [
            PointStruct(id=str(uuid.uuid5(self.NAMESPACE, cid)), vector=vec, payload={**p, "chunk_id": cid})
            for cid, vec, p in zip(ids, vectors, payloads)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        if self.dim is None or not self.client.collection_exists(self.collection):
            return []
        res = self.client.query_points(self.collection, query=vector, limit=k, with_payload=True)
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count
