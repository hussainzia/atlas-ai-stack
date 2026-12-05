"""Provider adapters. Each one speaks its vendor's API and returns a common result."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from atlas.common.text import count_tokens, hash_embed, split_sentences, tokenize
from atlas.gateway.config import ProviderConfig

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class ProviderError(Exception):
    def __init__(self, provider: str, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status
        self.retryable = retryable


@dataclass
class ChatRequest:
    messages: list[dict[str, str]]
    max_tokens: int = 512
    temperature: float = 0.2


@dataclass
class ChatResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    model: str
    provider: str
    prompt_tokens: int


class Provider:
    name: str

    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self.name = cfg.name
        self.client = client or httpx.AsyncClient(timeout=cfg.timeout_seconds)

    @property
    def available(self) -> bool:
        return self.cfg.enabled

    async def chat(self, model: str, req: ChatRequest) -> ChatResult:  # pragma: no cover - interface
        raise NotImplementedError

    async def embed(self, model: str, texts: list[str]) -> EmbedResult:
        raise ProviderError(self.name, "embeddings not supported", retryable=True)

    async def _post(self, url: str, json: dict, headers: dict | None = None) -> dict:
        try:
            resp = await self.client.post(url, json=json, headers=headers, timeout=self.cfg.timeout_seconds)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"connection error: {exc}") from exc
        if resp.status_code >= 400:
            retryable = resp.status_code in RETRYABLE_STATUS or resp.status_code in (401, 403)
            # 401/403 mean this provider's key is bad: another provider may still work.
            raise ProviderError(
                self.name, f"HTTP {resp.status_code}: {resp.text[:300]}", status=resp.status_code, retryable=retryable
            )
        return resp.json()


class OpenAIProvider(Provider):
    @property
    def available(self) -> bool:
        return self.cfg.enabled and bool(self.cfg.api_key)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.api_key}"}

    async def chat(self, model: str, req: ChatRequest) -> ChatResult:
        data = await self._post(
            f"{self.cfg.base_url.rstrip('/')}/chat/completions",
            {"model": model, "messages": req.messages, "max_tokens": req.max_tokens, "temperature": req.temperature},
            self._headers(),
        )
        usage = data.get("usage") or {}
        return ChatResult(
            content=data["choices"][0]["message"].get("content") or "",
            model=data.get("model", model),
            provider=self.name,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=data,
        )

    async def embed(self, model: str, texts: list[str]) -> EmbedResult:
        data = await self._post(
            f"{self.cfg.base_url.rstrip('/')}/embeddings", {"model": model, "input": texts}, self._headers()
        )
        vectors = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        return EmbedResult(vectors, model, self.name, (data.get("usage") or {}).get("prompt_tokens", 0))


class AnthropicProvider(Provider):
    @property
    def available(self) -> bool:
        return self.cfg.enabled and bool(self.cfg.api_key)

    async def chat(self, model: str, req: ChatRequest) -> ChatResult:
        system = "\n\n".join(m["content"] for m in req.messages if m["role"] == "system")
        messages = [m for m in req.messages if m["role"] != "system"]
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }
        if system:
            body["system"] = system
        data = await self._post(
            f"{self.cfg.base_url.rstrip('/')}/v1/messages",
            body,
            {"x-api-key": self.cfg.api_key, "anthropic-version": "2023-06-01"},
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return ChatResult(
            content=text,
            model=data.get("model", model),
            provider=self.name,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            raw=data,
        )


class OllamaProvider(Provider):
    async def chat(self, model: str, req: ChatRequest) -> ChatResult:
        data = await self._post(
            f"{self.cfg.base_url.rstrip('/')}/api/chat",
            {
                "model": model,
                "messages": req.messages,
                "stream": False,
                "options": {"temperature": req.temperature, "num_predict": req.max_tokens},
            },
        )
        return ChatResult(
            content=data.get("message", {}).get("content", ""),
            model=model,
            provider=self.name,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            raw=data,
        )

    async def embed(self, model: str, texts: list[str]) -> EmbedResult:
        data = await self._post(f"{self.cfg.base_url.rstrip('/')}/api/embed", {"model": model, "input": texts})
        return EmbedResult(data["embeddings"], model, self.name, data.get("prompt_eval_count", 0))


_BLOCK_RE = re.compile(r"^\[(\d+)\][^\n]*\n?(.*?)(?=^\[\d+\]|\Z)", re.S | re.M)


class MockProvider(Provider):
    """Offline provider. For RAG-style prompts it answers extractively with real
    citations, so the full pipeline (including citation verification) is testable
    without any API key."""

    async def chat(self, model: str, req: ChatRequest) -> ChatResult:
        prompt = req.messages[-1]["content"] if req.messages else ""
        content = self._answer(prompt)
        prompt_text = " ".join(m["content"] for m in req.messages)
        return ChatResult(
            content=content,
            model=model,
            provider=self.name,
            prompt_tokens=count_tokens(prompt_text),
            completion_tokens=count_tokens(content),
        )

    async def embed(self, model: str, texts: list[str]) -> EmbedResult:
        return EmbedResult([hash_embed(t) for t in texts], model, self.name, sum(count_tokens(t) for t in texts))

    @staticmethod
    def _answer(prompt: str) -> str:
        question = prompt
        m = re.search(r"Question:\s*(.+)", prompt)
        if m:
            question = m.group(1).strip()
        q_tokens = set(tokenize(question))
        context = re.split(r"\n\s*Question:", prompt)[0]
        scored: list[tuple[float, int, str]] = []
        for block in _BLOCK_RE.finditer(context):
            idx = int(block.group(1))
            for sent in split_sentences(block.group(2)):
                s_tokens = set(tokenize(sent))
                if not s_tokens or len(sent) < 25:
                    continue
                overlap = len(q_tokens & s_tokens)
                if overlap:
                    scored.append((overlap / (len(q_tokens) ** 0.5 * len(s_tokens) ** 0.25), idx, sent))
        if not scored:
            if _BLOCK_RE.search(prompt):
                return "I don't know based on the provided sources."
            return f"(mock) You said: {question[:400]}"
        scored.sort(key=lambda x: -x[0])
        seen, lines = set(), []
        for _, idx, sent in scored:
            if sent in seen:
                continue
            seen.add(sent)
            sent = sent.rstrip()
            if sent[-1:] not in ".!?":
                sent += "."
            lines.append(f"{sent[:-1]} [{idx}]{sent[-1]}")
            if len(lines) == 3:
                break
        return " ".join(lines)


PROVIDER_TYPES: dict[str, type[Provider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
    "mock": MockProvider,
}


def build_providers(configs: dict[str, ProviderConfig], client: httpx.AsyncClient | None = None) -> dict[str, Provider]:
    return {name: PROVIDER_TYPES[cfg.type](cfg, client) for name, cfg in configs.items()}
