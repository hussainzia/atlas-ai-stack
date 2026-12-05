"""Okapi BM25, small and incremental. Catches exact terms dense vectors miss
(repo names, acronyms like "RRF", error codes)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from atlas.common.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.doc_len:
            self.remove(doc_id)
        tokens = tokenize(text)
        self.doc_len[doc_id] = len(tokens)
        self.total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term][doc_id] = tf

    def remove(self, doc_id: str) -> None:
        self.total_len -= self.doc_len.pop(doc_id, 0)
        for term in list(self.postings):
            self.postings[term].pop(doc_id, None)
            if not self.postings[term]:
                del self.postings[term]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        n = len(self.doc_len)
        if not n:
            return []
        avgdl = self.total_len / n or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc_id, tf in posting.items():
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: -kv[1])[:k]
