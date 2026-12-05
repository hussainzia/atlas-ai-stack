"""The Mentor agent: routes each message to tools (RAG search, recommender, roadmap)
and returns a transparent trace of every step.

Routing is a cheap deterministic classifier on purpose: it costs nothing, never
hallucinates a tool name, and leaves the LLM budget for the answer itself.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from atlas.mentor.catalog import LEVELS, Repo, load_repos
from atlas.mentor.roadmap import build_roadmap, goal_tags, score_repo
from atlas.rag.pipeline import RAGPipeline

ROADMAP_RE = re.compile(r"\b(roadmap|plan|curriculum|study path|learning path|where (do|should) i start|schedule)\b", re.I)
RECOMMEND_RE = re.compile(r"\b(which (repo|course|one)|recommend|best (repo|course|resource)|should i (read|take|use|learn)|compare|vs\.?|versus)\b", re.I)
LIST_RE = re.compile(r"\b(list|show|what are) (all |the )?(repos|repositories|resources|courses)\b", re.I)


@dataclass
class Step:
    tool: str
    input: dict
    output_summary: str
    ms: float


@dataclass
class MentorReply:
    intent: str
    answer: str
    data: dict = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"intent": self.intent, "answer": self.answer, "data": self.data, "steps": [s.__dict__ for s in self.steps]}


def parse_plan_args(text: str) -> dict:
    args: dict = {}
    if m := re.search(r"(\d+)\s*(?:weeks?|wks?)", text, re.I):
        args["weeks"] = int(m.group(1))
    elif m := re.search(r"(\d+)\s*months?", text, re.I):
        args["weeks"] = int(m.group(1)) * 4
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hrs?|hours?)\s*(?:/|a|per|each)\s*(?:week|wk)", text, re.I):
        args["hours_per_week"] = float(m.group(1))
    for lvl in LEVELS:
        if re.search(rf"\b{lvl}\b", text, re.I):
            args["level"] = lvl
    if "level" not in args:
        if re.search(r"\b(new to|never|no experience|from scratch|newbie)\b", text, re.I):
            args["level"] = "beginner"
        elif re.search(r"\b(senior|experienced|swe|software engineer|already build)\b", text, re.I):
            args["level"] = "intermediate"
    return args


class MentorAgent:
    def __init__(self, pipeline: RAGPipeline, repos: list[Repo] | None = None):
        self.pipeline = pipeline
        self.repos = repos or load_repos()

    def route(self, message: str) -> str:
        if ROADMAP_RE.search(message):
            return "roadmap"
        if LIST_RE.search(message):
            return "list"
        if RECOMMEND_RE.search(message):
            return "recommend"
        return "ask"

    async def handle(self, message: str, *, chaos: str | None = None) -> MentorReply:
        intent = self.route(message)
        reply = MentorReply(intent, "")
        reply.steps.append(Step("router", {"message": message[:200]}, intent, 0.0))
        if intent == "roadmap":
            await self._roadmap(message, reply)
        elif intent == "list":
            self._list(reply)
        elif intent == "recommend":
            await self._recommend(message, reply, chaos)
        else:
            await self._ask(message, reply, chaos)
        return reply

    async def _ask(self, question: str, reply: MentorReply, chaos: str | None) -> None:
        t = time.perf_counter()
        res = await self.pipeline.answer(question, chaos=chaos)
        reply.answer = res["answer"]
        reply.data = res
        v = res.get("verification", {})
        reply.steps.append(
            Step(
                "rag.answer",
                {"question": question[:200]},
                f"{len(res.get('citations', []))} citations, grounded {v.get('grounded_ratio', 0):.0%}, "
                f"via {res.get('gateway', {}).get('provider', '?')}",
                round((time.perf_counter() - t) * 1000, 1),
            )
        )

    def _rank(self, message: str, level: str) -> list[tuple[Repo, float]]:
        tags = goal_tags(message)
        named = [r for r in self.repos if r.name.lower() in message.lower() or r.id in message.lower()]
        pool = named if len(named) >= 2 else self.repos
        return sorted(((r, score_repo(r, tags, level)) for r in pool), key=lambda x: -x[1])

    async def _recommend(self, message: str, reply: MentorReply, chaos: str | None) -> None:
        t = time.perf_counter()
        level = parse_plan_args(message).get("level", "beginner")
        ranked = self._rank(message, level)[:3]
        reply.steps.append(
            Step("recommender.rank", {"level": level}, ", ".join(f"{r.id}={s:.1f}" for r, s in ranked),
                 round((time.perf_counter() - t) * 1000, 1))
        )
        top = ranked[0][0]
        await self._ask(f"What does {top.name} cover and who is it best for?", reply, chaos)
        picks = "\n".join(f"{i}. **{r.name}** ({r.level}, ~{r.est_hours:g}h): {r.why}" for i, (r, _) in enumerate(ranked, 1))
        reply.answer = f"My picks for you:\n{picks}\n\n**About {top.name}:** {reply.answer}"
        reply.data["recommendations"] = [{**r.to_dict(), "score": round(s, 2)} for r, s in ranked]

    async def _roadmap(self, message: str, reply: MentorReply) -> None:
        t = time.perf_counter()
        args = parse_plan_args(message)
        rm = build_roadmap(goal=message, **args)
        reply.steps.append(
            Step("roadmap.build", args, f"{rm.weeks} weeks, {sum(len(w) for w in rm.weekly)} items",
                 round((time.perf_counter() - t) * 1000, 1))
        )
        reply.answer = rm.to_markdown()
        reply.data = rm.to_dict()

    def _list(self, reply: MentorReply) -> None:
        reply.answer = "\n".join(f"- **{r.name}** ({r.level}, {r.kind}): {r.why} {r.url}" for r in self.repos)
        reply.data = {"repos": [r.to_dict() for r in self.repos]}
        reply.steps.append(Step("catalog.list", {}, f"{len(self.repos)} repos", 0.0))
