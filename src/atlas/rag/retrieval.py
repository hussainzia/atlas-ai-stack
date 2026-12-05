"""Hybrid retrieval: dense + BM25, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from atlas.common.text import tokenize
from atlas.rag.bm25 import BM25Index
from atlas.rag.chunking import Chunk
from atlas.rag.embeddings import Embedder
from atlas.rag.vectorstore import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    score: float
    signals: dict[str, float | int | None] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60) -> dict[str, float]:
    """RRF: sum of 1/(k + rank). Robust because it ignores raw score scales,
    which differ wildly between cosine similarity and BM25."""
    fused: dict[str, float] = {}
    for ranking in rankings.values():
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class HeuristicReranker:
    """Dependency-free reranker: blends fused rank with query-term coverage,
    phrase matches and title matches. Swap in CrossEncoderReranker for real use."""

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        q = tokenize(query)
        if not q or not hits:
            return hits
        q_set, q_bigrams = set(q), set(zip(q, q[1:]))
        top_rrf = max(h.score for h in hits) or 1.0
        for h in hits:
            toks = tokenize(h.chunk.embed_text)
            t_set = set(toks)
            coverage = len(q_set & t_set) / len(q_set)
            phrase = len(q_bigrams & set(zip(toks, toks[1:]))) / len(q_bigrams) if q_bigrams else 0.0
            title = len(q_set & set(tokenize(h.chunk.title))) / len(q_set)
            score = 0.45 * (h.score / top_rrf) + 0.35 * coverage + 0.12 * phrase + 0.08 * title
            h.signals["rerank"] = round(score, 4)
            h.score = score
        return sorted(hits, key=lambda h: -h.score)


class CrossEncoderReranker:  # pragma: no cover - optional heavy dependency
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        scores = self.model.predict([(query, h.chunk.embed_text) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
            h.signals["rerank"] = round(float(s), 4)
        return sorted(hits, key=lambda h: -h.score)


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
    ):
        self.embedder = embedder
        self.store = store
        self.bm25 = BM25Index()
        self.reranker = reranker or HeuristicReranker()
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.chunks: dict[str, Chunk] = {}

    async def index(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors = await self.embedder.embed([c.embed_text for c in batch])
            self.store.upsert(
                [c.chunk_id for c in batch],
                vectors,
                [{"doc_id": c.doc_id, "title": c.title, "section": c.section, "url": c.url} for c in batch],
            )
            for c in batch:
                self.chunks[c.chunk_id] = c
                self.bm25.add(c.chunk_id, c.embed_text)
        return len(chunks)

    async def search(self, query: str, k: int = 6) -> list[Hit]:
        [qvec] = await self.embedder.embed([query])
        dense = [cid for cid, _ in self.store.search(qvec, self.candidates) if cid in self.chunks]
        sparse = [cid for cid, _ in self.bm25.search(query, self.candidates)]
        fused = reciprocal_rank_fusion({"dense": dense, "bm25": sparse}, self.rrf_k)
        hits = [
            Hit(
                self.chunks[cid],
                score,
                {
                    "dense_rank": dense.index(cid) + 1 if cid in dense else None,
                    "bm25_rank": sparse.index(cid) + 1 if cid in sparse else None,
                    "rrf": round(score, 5),
                },
            )
            for cid, score in sorted(fused.items(), key=lambda kv: -kv[1])
        ]
        return self.reranker.rerank(query, hits)[:k]
