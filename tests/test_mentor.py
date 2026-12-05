import pytest
from fastapi.testclient import TestClient

from atlas.gateway.app import create_app
from atlas.mentor.agent import MentorAgent, parse_plan_args
from atlas.mentor.catalog import load_repos, seed_documents
from atlas.mentor.roadmap import build_roadmap, goal_tags
from atlas.rag.embeddings import HashEmbedder
from atlas.rag.gateway_client import GatewayClient
from atlas.rag.pipeline import RAGPipeline
from atlas.rag.retrieval import HybridRetriever
from atlas.rag.vectorstore import InMemoryVectorStore
from atlas.server import create_server


def test_catalog_has_the_ten_repos_with_seed_docs():
    repos = load_repos()
    assert len(repos) == 10
    seeds = {d.metadata["repo_id"] for d in seed_documents()}
    assert {r.id for r in repos} <= seeds
    assert {"atlas-llm-gateway", "atlas-rag-pipeline"} <= seeds


@pytest.mark.parametrize("weeks,hours", [(1, 3), (4, 8), (8, 6), (12, 10)])
def test_roadmap_fits_time_budget(weeks, hours):
    rm = build_roadmap("production agents with rag", "intermediate", weeks, hours)
    assert len(rm.weekly) == weeks
    for items in rm.weekly:
        assert sum(i.hours for i in items) <= hours + 1.0  # small crumb merge allowed
    total = sum(i.hours for w in rm.weekly for i in w)
    assert total <= weeks * hours + 1.0


def test_roadmap_beginner_starts_with_a_course_and_ends_with_capstones():
    rm = build_roadmap("I'm new to AI and want to build agents", "beginner", 10, 6)
    first = rm.weekly[0][0]
    assert first.kind == "study" and first.ref in {"generative-ai-for-beginners", "ai-agents-for-beginners"}
    kinds = [i.kind for w in rm.weekly for i in w]
    assert kinds[-1] == "capstone" and "capstone-gateway" in {i.ref for w in rm.weekly for i in w}
    assert "## Week 10" in rm.to_markdown()


def test_goal_tags_map_synonyms():
    tags = goal_tags("ship reliable agents with good observability")
    assert {"production", "observability", "agents"} <= set(tags)
    assert "ship" not in tags


def test_parse_plan_args():
    assert parse_plan_args("a 6 week plan, 10 hours per week, I'm a senior SWE") == {
        "weeks": 6, "hours_per_week": 10.0, "level": "intermediate"
    }
    assert parse_plan_args("3 months from scratch")["weeks"] == 12


@pytest.fixture
async def agent():
    gw = GatewayClient.in_process(create_app())
    pipe = RAGPipeline(HybridRetriever(HashEmbedder(), InMemoryVectorStore()), gw)
    await pipe.ingest(seed_documents())
    yield MentorAgent(pipe)
    await gw.aclose()


@pytest.mark.parametrize(
    "msg,intent",
    [
        ("Build me a learning roadmap for RAG", "roadmap"),
        ("Which course should I take for prompting?", "recommend"),
        ("Compare GenAI Agents vs Agents Towards Production", "recommend"),
        ("list all repos", "list"),
        ("What is metacognition in agents?", "ask"),
    ],
)
def test_router(msg, intent):
    assert MentorAgent.__new__(MentorAgent).route(msg) == intent


async def test_agent_ask_and_recommend(agent):
    r = await agent.handle("What frameworks does the Hugging Face Agents Course teach?")
    assert r.intent == "ask" and r.data["citations"]
    assert any("huggingface" in c["url"] for c in r.data["citations"])

    r = await agent.handle("Compare GenAI Agents vs Agents Towards Production for deployment")
    assert r.intent == "recommend"
    assert r.data["recommendations"][0]["id"] == "agents-towards-production"
    assert [s.tool for s in r.steps] == ["router", "recommender.rank", "rag.answer"]


def test_server_endpoints():
    gw = GatewayClient.in_process(create_app())
    with TestClient(create_server(gw, load_readmes=False)) as c:
        assert c.get("/api/health").json()["index"]["chunks"] > 20
        assert len(c.get("/api/repos").json()["repos"]) == 10
        r = c.post("/api/mentor", json={"message": "How does hybrid search use BM25?"}).json()
        assert r["intent"] == "ask" and r["data"]["verification"]["grounded_ratio"] > 0
        assert c.post("/api/ingest", json={"documents": [{"title": "Zebra", "text": "Zebras sleep standing up."}]}).status_code == 200
        q = c.post("/api/query", json={"question": "How do zebras sleep?"}).json()
        assert q["citations"][0]["title"] == "Zebra"
        assert "## Week 1" in c.get("/api/roadmap", params={"format": "md"}).text
        g = c.get("/api/gateway").json()
        assert g["usage"]["team"] == "mentor" and "mock" in g["status"]["providers"]
        assert "<html" in c.get("/").text.lower()
