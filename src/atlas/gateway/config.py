from __future__ import annotations

import hmac
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "gateway.yaml"


def _default_config_path() -> Path:
    env = os.environ.get("ATLAS_GATEWAY_CONFIG")
    if env:
        return Path(env)
    cwd = Path.cwd() / "config" / "gateway.yaml"
    return cwd if cwd.exists() else DEFAULT_CONFIG


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class RouteTarget(BaseModel):
    provider: str
    model: str


class RateLimit(BaseModel):
    requests_per_minute: float = 60
    burst: int = 10


class Team(BaseModel):
    name: str
    api_key: str
    monthly_budget_usd: float = 10.0
    rate_limit: RateLimit = Field(default_factory=RateLimit)
    routes: list[str] = Field(default_factory=list)


class ProviderConfig(BaseModel):
    name: str
    type: str
    api_key: str = ""
    base_url: str = ""
    enabled: bool = True
    timeout_seconds: float = 60


class Price(BaseModel):
    input: float = 0.0
    output: float = 0.0


class CircuitConfig(BaseModel):
    failure_threshold: int = 3
    cooldown_seconds: float = 30


class GatewayConfig(BaseModel):
    redis_url: str = ""
    allow_chaos: bool = False
    circuit_breaker: CircuitConfig = Field(default_factory=CircuitConfig)
    providers: dict[str, ProviderConfig]
    routes: dict[str, list[RouteTarget]]
    embedding_routes: dict[str, list[RouteTarget]] = Field(default_factory=dict)
    pricing: dict[str, Price] = Field(default_factory=dict)
    teams: dict[str, Team]

    def team_for_key(self, api_key: str) -> Team | None:
        # Check every team with a constant-time compare so timing can't leak key bytes.
        found = None
        for team in self.teams.values():
            if api_key and team.api_key and hmac.compare_digest(team.api_key.encode(), api_key.encode()):
                found = team
        return found

    def cost_usd(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        price = self.pricing.get(model)
        if not price:
            return 0.0
        return (prompt_tokens * price.input + completion_tokens * price.output) / 1_000_000


PAID_PROVIDER_TYPES = {"anthropic", "openai"}


def safety_problems(cfg: GatewayConfig) -> list[str]:
    """Settings that are fine for a demo but dangerous once real provider keys (real money) are configured."""
    problems = []
    for team in cfg.teams.values():
        if team.api_key.endswith("-dev-key"):
            problems.append(f"team '{team.name}' uses the public default key; set ATLAS_{team.name.upper()}_KEY")
        elif team.api_key and len(team.api_key) < 16:
            problems.append(f"team '{team.name}' key is shorter than 16 characters")
    if cfg.allow_chaos:
        problems.append("allow_chaos is on: any client can force provider failures (set ATLAS_ALLOW_CHAOS=false)")
    return problems


def paid_providers(cfg: GatewayConfig) -> list[str]:
    return [p.name for p in cfg.providers.values() if p.type in PAID_PROVIDER_TYPES and p.enabled and p.api_key]


def load_config(path: str | Path | None = None) -> GatewayConfig:
    path = Path(path) if path else _default_config_path()
    raw = _expand(yaml.safe_load(path.read_text()))
    providers = {}
    for name, p in raw.get("providers", {}).items():
        p = dict(p)
        p["enabled"] = _truthy(p.get("enabled", True))
        providers[name] = ProviderConfig(name=name, **p)
    teams = {name: Team(name=name, **t) for name, t in raw.get("teams", {}).items()}
    return GatewayConfig(
        redis_url=raw.get("redis_url") or "",
        allow_chaos=_truthy(raw.get("allow_chaos", False)),
        circuit_breaker=CircuitConfig(**(raw.get("circuit_breaker") or {})),
        providers=providers,
        routes=raw.get("routes", {}),
        embedding_routes=raw.get("embedding_routes", {}),
        pricing=raw.get("pricing", {}),
        teams=teams,
    )
