"""Small, dependency-free text utilities shared by the gateway and RAG."""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to was we what
    when where which who why will with you your about should would could also just more most
    some any all not no yes use used using via""".split()
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[\"'(])|\n{2,}|\n(?=[-*•]\s)", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def count_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) used when a provider reports no usage."""
    return max(1, math.ceil(len(text) / 4))


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


def hash_embed(text: str, dim: int = 384) -> list[float]:
    """Deterministic feature-hashing embedding (unigrams + bigrams + char trigrams).

    Not as good as a neural embedder, but it is offline, fast and good enough
    for lexical-semantic matching, so the whole stack runs with zero API keys.
    """
    vec = np.zeros(dim, dtype=np.float32)
    toks = tokenize(text)
    feats: list[tuple[str, float]] = [(t, 1.0) for t in toks]
    feats += [(f"{a}_{b}", 0.7) for a, b in zip(toks, toks[1:])]
    for t in toks:
        padded = f"#{t}#"
        feats += [(f"c:{padded[i:i + 3]}", 0.25) for i in range(len(padded) - 2)]
    for feat, weight in feats:
        idx, sign = _bucket(feat, dim)
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()
