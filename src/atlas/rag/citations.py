"""Citation verification: does each cited source actually support the sentence?

LLMs happily attach [3] to a sentence that source 3 never says. We check every
claim sentence against the chunks it cites with lexical support scoring, and
report (or strip) the ones that don't hold up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from atlas.common.text import split_sentences, tokenize

_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_ABSTAIN_RE = re.compile(r"\b(i don't know|not (?:in|covered by) the (?:provided )?sources|no (?:relevant )?information)\b", re.I)


@dataclass
class SentenceCheck:
    sentence: str
    cited: list[int]
    supported_by: list[int]
    invalid: list[int]
    support: float
    verdict: str  # supported | unsupported | uncited | abstain


@dataclass
class Verification:
    sentences: list[SentenceCheck] = field(default_factory=list)

    @property
    def claims(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.verdict != "abstain"]

    @property
    def grounded_ratio(self) -> float:
        claims = self.claims
        if not claims:
            return 1.0
        return sum(s.verdict == "supported" for s in claims) / len(claims)

    @property
    def used_sources(self) -> list[int]:
        return sorted({n for s in self.sentences for n in s.supported_by})

    def to_dict(self) -> dict:
        return {
            "grounded_ratio": round(self.grounded_ratio, 3),
            "supported": sum(s.verdict == "supported" for s in self.sentences),
            "unsupported": sum(s.verdict == "unsupported" for s in self.sentences),
            "uncited": sum(s.verdict == "uncited" for s in self.sentences),
            "sentences": [s.__dict__ for s in self.sentences],
        }


def support_score(claim: str, source: str) -> float:
    """Share of the claim's content words (and bigrams) that appear in the source."""
    c = tokenize(_CITE_RE.sub("", claim))
    if not c:
        return 1.0
    s = tokenize(source)
    s_set = set(s)
    uni = sum(t in s_set for t in c) / len(c)
    c_bi = set(zip(c, c[1:]))
    if not c_bi:
        return uni
    bi = len(c_bi & set(zip(s, s[1:]))) / len(c_bi)
    return 0.7 * uni + 0.3 * bi


def verify(answer: str, sources: dict[int, str], threshold: float = 0.45) -> Verification:
    out = Verification()
    for sent in split_sentences(answer):
        cited = sorted({int(n) for group in _CITE_RE.findall(sent) for n in re.split(r"\s*,\s*", group)})
        if not cited:
            verdict = "abstain" if _ABSTAIN_RE.search(sent) or len(tokenize(sent)) < 3 else "uncited"
            out.sentences.append(SentenceCheck(sent, [], [], [], 0.0, verdict))
            continue
        invalid = [n for n in cited if n not in sources]
        scores = {n: support_score(sent, sources[n]) for n in cited if n in sources}
        supported = [n for n, sc in scores.items() if sc >= threshold]
        best = max(scores.values(), default=0.0)
        verdict = "supported" if supported else "unsupported"
        out.sentences.append(SentenceCheck(sent, cited, supported, invalid, round(best, 3), verdict))
    return out


def strip_unsupported(verification: Verification) -> str:
    kept = [s.sentence for s in verification.sentences if s.verdict in ("supported", "abstain")]
    return " ".join(kept) if kept else "I couldn't find a well-supported answer in the sources."
