"""Deterministic curriculum planner: goal + level + time budget -> week-by-week roadmap
that walks the 10 repos and ends by building the Atlas capstones yourself."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from atlas.common.text import tokenize
from atlas.mentor.catalog import LEVELS, Repo, load_repos

GOAL_SYNONYMS: list[tuple[str, list[str]]] = [
    (r"production|deploy|ship|scal|reliab|real[- ]world", ["production", "deployment", "observability", "evaluation", "security"]),
    (r"\brag\b|retriev|search|document|knowledge", ["rag", "agentic-rag"]),
    (r"agent", ["agents", "design-patterns", "tool-use", "multi-agent"]),
    (r"fine[- ]?tun|train|quantiz|align", ["fine-tuning", "quantization", "evaluation"]),
    (r"prompt", ["prompting", "react", "chain-of-thought"]),
    (r"portfolio|project|job|interview|hire|resume", ["projects", "apps", "portfolio"]),
    (r"multi[- ]?agent|team|crew|swarm", ["multi-agent"]),
    (r"\bmcp\b|tool", ["mcp", "tool-use", "tool-integration"]),
    (r"eval|observab|monitor|trac|debug", ["evaluation", "observability", "tracing"]),
    (r"secur|safety|guardrail|inject", ["security"]),
    (r"basic|fundamental|beginner|start|zero|scratch|new to", ["fundamentals", "prompting"]),
    (r"langgraph|llamaindex|smolagents|framework", ["langgraph", "smolagents", "llamaindex", "frameworks"]),
    (r"memory", ["memory"]),
]

KIND_ORDER = {"course": 0, "guide": 0, "tutorials": 1, "project-gallery": 2, "project-list": 3, "landscape-list": 3}

CAPSTONES = [
    {
        "id": "capstone-gateway",
        "title": "Capstone 1: LLM Gateway with Fallback Routing",
        "hours": 10,
        "code": "src/atlas/gateway/",
        "tasks": [
            "Run `atlas demo` and watch a chaos-injected failover in Grafana",
            "Add a new provider adapter (e.g. Gemini or Mistral) to the fallback chain",
            "Add per-route budgets or a cost-aware router that picks the cheapest healthy provider",
            "Load-test with 2 gateway replicas to prove the Redis token bucket holds globally",
        ],
    },
    {
        "id": "capstone-rag",
        "title": "Capstone 2: RAG Pipeline with Hybrid Search",
        "hours": 10,
        "code": "src/atlas/rag/",
        "tasks": [
            "Index your own docs: `POST /api/ingest`",
            "Compare dense-only vs BM25-only vs hybrid on 20 questions you write",
            "Switch on the cross-encoder reranker and measure grounded_ratio before/after",
            "Turn on strict mode and inspect which sentences get dropped and why",
        ],
    },
    {
        "id": "capstone-agent",
        "title": "Capstone 3: Ship an Agent on Top",
        "hours": 8,
        "code": "src/atlas/mentor/",
        "tasks": [
            "Give the Mentor a new tool (e.g. 'fetch latest commits for a repo')",
            "Trace one agent run end to end in Jaeger",
            "Write 10 eval cases for the Mentor and run them in CI",
        ],
    },
]


@dataclass
class WeekItem:
    kind: str  # study | capstone
    ref: str
    title: str
    hours: float
    focus: list[str] = field(default_factory=list)
    url: str = ""
    tasks: list[str] = field(default_factory=list)


@dataclass
class Roadmap:
    goal: str
    level: str
    weeks: int
    hours_per_week: float
    goal_tags: list[str]
    weekly: list[list[WeekItem]]
    skipped: list[dict]

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "level": self.level,
            "weeks": self.weeks,
            "hours_per_week": self.hours_per_week,
            "goal_tags": self.goal_tags,
            "plan": [
                {"week": i + 1, "hours": round(sum(it.hours for it in items), 1), "items": [it.__dict__ for it in items]}
                for i, items in enumerate(self.weekly)
            ],
            "skipped": self.skipped,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Roadmap: {self.goal}",
            f"_Level: {self.level} · {self.weeks} weeks × {self.hours_per_week:g} h/week · focus: {', '.join(self.goal_tags) or 'general'}_",
            "",
        ]
        for i, items in enumerate(self.weekly, start=1):
            lines.append(f"## Week {i}")
            for it in items:
                if it.kind == "study":
                    focus = f" (focus: {', '.join(it.focus)})" if it.focus else ""
                    lines.append(f"- **{it.title}** · {it.hours:g}h{focus}  \n  {it.url}")
                else:
                    lines.append(f"- 🛠️ **{it.title}** · {it.hours:g}h · code: `{it.url}`")
                    lines += [f"  - [ ] {t}" for t in it.tasks]
            lines.append("")
        if self.skipped:
            lines.append("**Saved for later:** " + ", ".join(f"{s['name']} ({s['reason']})" for s in self.skipped))
        return "\n".join(lines)


def goal_tags(goal: str) -> list[str]:
    g = goal.lower()
    tags: list[str] = []
    for pattern, mapped in GOAL_SYNONYMS:
        if re.search(pattern, g):
            tags += [t for t in mapped if t not in tags]
    known = {t for r in load_repos() for t in r.tags}
    for tok in tokenize(goal):
        if tok in known and tok not in tags:
            tags.append(tok)
    return tags


def score_repo(repo: Repo, tags: list[str], level: str) -> float:
    rel = sum(1.0 for t in tags if t in repo.tags) + 0.5 * sum(
        1 for t in tags for rt in repo.tags if t != rt and (t in rt or rt in t)
    )
    gap = LEVELS.index(repo.level) - LEVELS.index(level)
    level_fit = {-2: -1.5, -1: -0.6, 0: 1.0, 1: 0.4, 2: -1.2}[gap]
    return rel + level_fit


def build_roadmap(
    goal: str = "become an AI agent engineer",
    level: str = "beginner",
    weeks: int = 8,
    hours_per_week: float = 6,
    repos: list[Repo] | None = None,
) -> Roadmap:
    level = level if level in LEVELS else "beginner"
    weeks = max(1, min(int(weeks), 52))
    hours_per_week = max(1.0, float(hours_per_week))
    repos = repos or load_repos()
    tags = goal_tags(goal)
    total = weeks * hours_per_week

    capstones = [c for c in CAPSTONES if c["id"] != "capstone-agent" or "agents" in tags]
    reserve = min(sum(c["hours"] for c in capstones), total * 0.35)
    budget = total - reserve

    ranked = sorted(repos, key=lambda r: -score_repo(r, tags, level))
    if level == "beginner":  # beginners always get a guided course first
        first = next(r for r in ranked if r.level == "beginner" and r.kind == "course")
        ranked.remove(first)
        ranked.insert(0, first)

    chosen: list[tuple[Repo, float]] = []
    skipped: list[dict] = []
    remaining = budget
    for r in ranked:
        s = score_repo(r, tags, level)
        if s <= 0 and chosen:
            skipped.append({"id": r.id, "name": r.name, "reason": "less relevant to your goal"})
            continue
        if remaining < 2:
            skipped.append({"id": r.id, "name": r.name, "reason": "out of time budget"})
            continue
        cap = budget * 0.4 if budget > 12 else budget  # keep at least two sources when time allows
        hours = min(r.est_hours, remaining, max(cap, 4))
        if hours < r.est_hours and hours < 4:
            skipped.append({"id": r.id, "name": r.name, "reason": "out of time budget"})
            continue
        chosen.append((r, hours))
        remaining -= hours

    chosen.sort(key=lambda rh: (LEVELS.index(rh[0].level), KIND_ORDER.get(rh[0].kind, 2), -score_repo(rh[0], tags, level)))

    queue: list[WeekItem] = []
    for r, hours in chosen:
        focus = [t for t in r.tags if t in tags][:4] or r.tags[:3]
        title = r.name if hours >= r.est_hours else f"{r.name} (focused subset)"
        queue.append(WeekItem("study", r.id, title, hours, focus, r.url))
    capstone_hours = total - sum(it.hours for it in queue)
    scale = min(1.0, capstone_hours / sum(c["hours"] for c in capstones)) if capstones else 0
    for c in capstones:
        h = math.floor(c["hours"] * scale)
        if h >= 2:
            queue.append(WeekItem("capstone", c["id"], c["title"], h, [], c["code"], c["tasks"]))

    weekly: list[list[WeekItem]] = [[] for _ in range(weeks)]
    w, left = 0, hours_per_week
    for item in queue:
        hours = item.hours
        while hours > 1e-9 and w < weeks:
            if left < 1.5 and hours > left:  # don't start a new item in a sub-hour gap
                w, left = w + 1, hours_per_week
                continue
            take = min(hours, left)
            if hours - take < 1:  # don't leave a sub-hour crumb for next week
                take = hours
            first = hours == item.hours
            title = item.title if first else f"{item.title} (cont.)"
            weekly[w].append(
                WeekItem(item.kind, item.ref, title, round(take, 1), item.focus, item.url, item.tasks if first else [])
            )
            hours -= take
            left -= take
            if left <= 1e-9:
                w, left = w + 1, hours_per_week
    return Roadmap(goal, level, weeks, hours_per_week, tags, weekly, skipped)
