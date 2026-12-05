"""The curated repos plus the documents the Mentor's RAG index is built from."""

from __future__ import annotations

import asyncio
import html
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

from atlas.rag.chunking import Document

HERE = Path(__file__).resolve().parent
KNOWLEDGE_DIR = HERE / "knowledge"
DATA_DIR = Path(os.environ.get("ATLAS_DATA_DIR", HERE.parents[2] / "data"))
README_DIR = DATA_DIR / "readmes"
LEVELS = ("beginner", "intermediate", "advanced")


@dataclass
class Repo:
    id: str
    name: str
    repo: str
    level: str
    kind: str
    est_hours: float
    tags: list[str]
    why: str
    alt_repos: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}"

    def to_dict(self) -> dict:
        return {**self.__dict__, "url": self.url}


def load_repos(path: Path = HERE / "repos.yaml") -> list[Repo]:
    return [Repo(**r) for r in yaml.safe_load(path.read_text())["repos"]]


def _title(md: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", md, re.M)
    return m.group(1).strip() if m else fallback


def seed_documents(repos: list[Repo] | None = None) -> list[Document]:
    by_id = {r.id: r for r in (repos or load_repos())}
    docs = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text()
        repo = by_id.get(path.stem)
        url = repo.url if repo else f"atlas://docs/{path.stem}"
        docs.append(Document(f"seed:{path.stem}", _title(text, path.stem), text, url, {"source": "seed", "repo_id": path.stem}))
    return docs


def clean_readme(md: str, limit: int = 120_000) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)                      # images and badges
    md = re.sub(r"<(?:img|br|hr|a|/a|div|/div|p|/p|picture|/picture|source|td|/td|tr|/tr|table|/table|sup|/sup)[^>]*>", " ", md)
    md = re.sub(r"\[([^\]]+)\]\((?:https?://)[^)]*\)", r"\1", md)       # keep link text
    md = re.sub(r"<h(\d)[^>]*>(.*?)</h\1>", lambda m: "#" * int(m.group(1)) + " " + m.group(2), md, flags=re.S)
    md = html.unescape(re.sub(r"<[^>]+>", " ", md))
    md = re.sub(r"[ \t]{2,}", " ", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()[:limit]


async def fetch_readmes(repos: list[Repo] | None = None, out_dir: Path = README_DIR) -> dict[str, str]:
    """Download each repo's live README (tries alt repo names after renames/transfers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}

    async def one(client: httpx.AsyncClient, repo: Repo) -> None:
        for name in [repo.repo, *repo.alt_repos]:
            for branch in ("HEAD", "main", "master"):
                r = await client.get(f"https://raw.githubusercontent.com/{name}/{branch}/README.md")
                if r.status_code == 200 and r.text.strip():
                    (out_dir / f"{repo.id}.md").write_text(r.text)
                    results[repo.id] = f"ok ({name}, {len(r.text):,} chars)"
                    return
        results[repo.id] = "not found"

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        await asyncio.gather(*(one(client, r) for r in (repos or load_repos())))
    return results


def readme_documents(repos: list[Repo] | None = None, in_dir: Path = README_DIR) -> list[Document]:
    docs = []
    for repo in repos or load_repos():
        path = in_dir / f"{repo.id}.md"
        if path.exists():
            text = clean_readme(path.read_text())
            docs.append(
                Document(f"readme:{repo.id}", f"{repo.name} (README)", text, repo.url, {"source": "readme", "repo_id": repo.id})
            )
    return docs
