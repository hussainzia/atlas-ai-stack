"""RAG pipeline: retrieve -> prompt -> generate (via gateway) -> verify citations."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from atlas.rag.chunking import Document, chunk_document
from atlas.rag.citations import strip_unsupported, verify
from atlas.rag.embeddings import Embedder, GatewayEmbedder, HashEmbedder
from atlas.rag.gateway_client import GatewayClient
from atlas.rag.retrieval import Hit, HybridRetriever
from atlas.rag.vectorstore import InMemoryVectorStore, QdrantVectorStore

SYSTEM_PROMPT = """You are a precise technical assistant.
Answer ONLY from the numbered sources provided.
Every factual sentence must end with citation markers like [1] or [2, 3] that point to the sources supporting it.
Never cite a source for something it does not say.
If the sources do not contain the answer, reply exactly: "I don't know based on the provided sources."
Be concise: at most 6 sentences unless asked for more."""


@dataclass
class RAGConfig:
    top_k: int = 6
    candidates: int = 20
    route: str = "smart"
    strict: bool = False           # drop unsupported sentences instead of flagging them
    support_threshold: float = 0.45
    max_context_chars: int = 9000


def format_sources(hits: list[Hit], max_chars: int) -> tuple[str, dict[int, str]]:
    blocks, sources, used = [], {}, 0
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        where = f"{c.title} > {c.section}" if c.section else c.title
        block = f"[{i}] {where} ({c.url})\n{c.text}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        sources[i] = c.embed_text
        used += len(block)
    return "\n\n".join(blocks), sources


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, gateway: GatewayClient, config: RAGConfig | None = None):
        self.retriever = retriever
        self.gateway = gateway
        self.config = config or RAGConfig()

    @classmethod
    def from_env(cls, gateway: GatewayClient) -> "RAGPipeline":
        embedder: Embedder = (
            GatewayEmbedder(gateway) if os.environ.get("ATLAS_EMBEDDER", "hash") == "gateway" else HashEmbedder()
        )
        store_kind = os.environ.get("ATLAS_VECTOR_STORE", "memory")
        if store_kind == "qdrant":
            store = QdrantVectorStore(os.environ.get("ATLAS_QDRANT_COLLECTION", "atlas"), os.environ.get("QDRANT_URL"))
        else:
            store = InMemoryVectorStore()
        reranker = None
        if os.environ.get("ATLAS_RERANKER") == "cross-encoder":  # pragma: no cover
            from atlas.rag.retrieval import CrossEncoderReranker

            reranker = CrossEncoderReranker()
        return cls(HybridRetriever(embedder, store, reranker), gateway)

    async def ingest(self, docs: list[Document]) -> dict:
        chunks = [c for d in docs for c in chunk_document(d)]
        n = await self.retriever.index(chunks)
        return {"documents": len(docs), "chunks": n, "total_chunks": len(self.retriever.chunks)}

    async def answer(
        self, question: str, *, top_k: int | None = None, route: str | None = None, strict: bool | None = None,
        chaos: str | None = None,
    ) -> dict:
        cfg = self.config
        t0 = time.perf_counter()
        hits = await self.retriever.search(question, top_k or cfg.top_k)
        t_retrieve = time.perf_counter() - t0
        if not hits:
            return {"answer": "I don't know based on the provided sources.", "citations": [], "retrieval": []}

        context, sources = format_sources(hits, cfg.max_context_chars)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
        ]
        raw, gw = await self.gateway.chat(messages, route=route or cfg.route, chaos=chaos)
        check = verify(raw, sources, cfg.support_threshold)
        final = strip_unsupported(check) if (cfg.strict if strict is None else strict) else raw

        citations = [
            {
                "n": n,
                "title": hits[n - 1].chunk.title,
                "section": hits[n - 1].chunk.section,
                "url": hits[n - 1].chunk.url,
                "snippet": hits[n - 1].chunk.text[:280],
            }
            for n in check.used_sources
        ]
        return {
            "answer": final,
            "raw_answer": raw,
            "citations": citations,
            "verification": check.to_dict(),
            "retrieval": [
                {"n": i, "title": h.chunk.title, "section": h.chunk.section, "score": round(h.score, 4), **h.signals}
                for i, h in enumerate(hits[: len(sources)], start=1)
            ],
            "gateway": gw,
            "timings_ms": {"retrieve": round(t_retrieve * 1000, 1), "total": round((time.perf_counter() - t0) * 1000, 1)},
        }
