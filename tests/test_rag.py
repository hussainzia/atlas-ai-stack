import pytest

from atlas.gateway.app import create_app
from atlas.mentor.catalog import clean_readme, seed_documents
from atlas.rag.bm25 import BM25Index
from atlas.rag.chunking import Document, chunk_document
from atlas.rag.citations import strip_unsupported, verify
from atlas.rag.embeddings import GatewayEmbedder, HashEmbedder
from atlas.rag.gateway_client import GatewayClient
from atlas.rag.pipeline import RAGConfig, RAGPipeline
from atlas.rag.retrieval import HybridRetriever, reciprocal_rank_fusion
from atlas.rag.vectorstore import InMemoryVectorStore, QdrantVectorStore

DOC = Document(
    "d1",
    "Guide",
    "# Guide\n\nIntro text about agents.\n\n## Retrieval\n\nBM25 finds exact keywords like error codes. "
    "Dense vectors find paraphrases.\n\n```\n# not a heading\n```\n\n## Serving\n\nUse a gateway for failover.",
    "https://x",
)


def test_chunking_tracks_heading_path_and_ignores_code_fences():
    chunks = chunk_document(DOC)
    sections = [c.section for c in chunks]
    assert "Guide > Retrieval" in sections and "Guide > Serving" in sections
    assert not any("not a heading" in s for s in sections)
    assert chunks[1].embed_text.startswith("Guide > Guide > Retrieval")


def test_chunking_respects_max_words():
    long = Document("d", "T", " ".join(f"Sentence number {i} is here." for i in range(300)))
    chunks = chunk_document(long, max_words=60)
    assert len(chunks) > 5
    assert all(len(c.text.split()) <= 70 for c in chunks)


def test_bm25_prefers_exact_terms():
    idx = BM25Index()
    idx.add("a", "reciprocal rank fusion merges rankings")
    idx.add("b", "dense embeddings capture meaning")
    idx.add("c", "nothing relevant here at all")
    assert idx.search("rank fusion")[0][0] == "a"
    idx.remove("a")
    assert all(d != "a" for d, _ in idx.search("rank fusion"))


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion({"dense": ["x", "y", "z"], "bm25": ["y", "x", "w"]})
    assert max(fused, key=fused.get) in {"x", "y"}
    assert fused["y"] > fused["z"] and fused["x"] > fused["w"]


@pytest.mark.parametrize("store_cls", [InMemoryVectorStore, QdrantVectorStore])
async def test_hybrid_retrieval_finds_the_right_repo(store_cls):
    r = HybridRetriever(HashEmbedder(), store_cls())
    await r.index([c for d in seed_documents() for c in chunk_document(d)])
    hits = await r.search("smolagents LlamaIndex LangGraph frameworks course", k=3)
    assert hits[0].chunk.title == "Hugging Face Agents Course"
    hits = await r.search("token bucket Redis Lua rate limiting", k=3)
    assert "Gateway" in hits[0].chunk.title
    assert {"dense_rank", "bm25_rank", "rrf", "rerank"} <= set(hits[0].signals)


def test_citation_verification_catches_fabricated_citations():
    sources = {1: "BM25 finds exact keywords like error codes.", 2: "Qdrant stores vectors."}
    answer = (
        "BM25 finds exact keywords like error codes [1]. "
        "BM25 was invented by Google in 2015 for image search [1]. "
        "Qdrant stores vectors [2]. Something uncited about dragons. Bad index [7]."
    )
    v = verify(answer, sources)
    verdicts = [s.verdict for s in v.sentences]
    assert verdicts == ["supported", "unsupported", "supported", "uncited", "unsupported"]
    assert v.sentences[-1].invalid == [7]
    assert v.grounded_ratio == pytest.approx(2 / 5)
    assert strip_unsupported(v) == "BM25 finds exact keywords like error codes [1]. Qdrant stores vectors [2]."


def test_abstention_is_not_penalised():
    v = verify("I don't know based on the provided sources.", {1: "x"})
    assert v.grounded_ratio == 1.0 and v.sentences[0].verdict == "abstain"


@pytest.fixture
def gateway():
    return GatewayClient.in_process(create_app())


async def test_pipeline_end_to_end_is_grounded(gateway):
    pipe = RAGPipeline(HybridRetriever(HashEmbedder(), InMemoryVectorStore()), gateway)
    await pipe.ingest(seed_documents())
    res = await pipe.answer("How does the circuit breaker in the gateway work?")
    assert res["citations"], res
    assert res["verification"]["grounded_ratio"] >= 0.66
    assert res["gateway"]["provider"] == "mock"
    assert all(c["url"] for c in res["citations"])


async def test_pipeline_strict_mode_and_route_override(gateway):
    pipe = RAGPipeline(HybridRetriever(HashEmbedder(), InMemoryVectorStore()), gateway, RAGConfig(strict=True))
    await pipe.ingest([DOC])
    res = await pipe.answer("What finds exact keywords?", route="fast")
    assert "[" in res["answer"] and res["gateway"]["route"] == "fast"


async def test_gateway_embedder_pins_model(gateway):
    emb = GatewayEmbedder(gateway)
    vecs = await emb.embed(["hello world"])
    assert len(vecs[0]) == 384 and emb.pinned == "mock:hash-384"


def test_clean_readme_strips_badges_and_html():
    md = '<div align="center"><img src="x.png"></div>\n![badge](https://img)\n# Title\n<h2>Sub</h2>\nSee [docs](https://d.io).'
    out = clean_readme(md)
    assert "img" not in out and "badge" not in out and "## Sub" in out and "See docs." in out
