"""Production safety checks, load test, alert rules and the runbook."""

import asyncio
import importlib.util
import re
from pathlib import Path

import httpx
import pytest
import yaml

from atlas.gateway.config import load_config, paid_providers, safety_problems

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_is_flagged_as_unsafe(gateway_config):
    problems = safety_problems(gateway_config)
    assert any("mentor" in p and "default key" in p for p in problems)
    assert any("allow_chaos" in p for p in problems)
    assert paid_providers(gateway_config) == []          # no provider keys in tests -> warnings stay quiet


def test_safe_config_has_no_problems(monkeypatch):
    for team in ("MENTOR", "RESEARCH", "INTERNS"):
        monkeypatch.setenv(f"ATLAS_{team}_KEY", f"{team.lower()}-0123456789abcdef")
    monkeypatch.setenv("ATLAS_ALLOW_CHAOS", "false")
    assert safety_problems(load_config()) == []
    monkeypatch.setenv("ATLAS_INTERNS_KEY", "short")
    assert safety_problems(load_config()) == ["team 'interns' key is shorter than 16 characters"]


def test_production_mode_refuses_unsafe_config(monkeypatch, gateway_config):
    from atlas.gateway.app import create_app

    monkeypatch.setenv("ATLAS_ENV", "production")
    with pytest.raises(RuntimeError, match="default key"):
        create_app(gateway_config)


def test_warns_when_paid_provider_enabled_with_dev_keys(monkeypatch, caplog):
    from atlas.gateway.app import create_app

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = load_config()
    assert paid_providers(cfg) == ["openai"]
    with caplog.at_level("WARNING", logger="atlas.gateway"):
        create_app(cfg)
    assert "UNSAFE with paid providers" in caplog.text


def test_loadtest_team_is_off_without_a_key(gateway_config):
    assert gateway_config.teams["loadtest"].api_key == ""
    assert gateway_config.team_for_key("") is None
    assert gateway_config.team_for_key("anything") is None


def _load_script():
    spec = importlib.util.spec_from_file_location("loadtest", ROOT / "scripts" / "loadtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_test_against_gateway(monkeypatch):
    from atlas.gateway.app import create_app

    monkeypatch.setenv("ATLAS_LOADTEST_KEY", "load-test-key-0123456789")
    app = create_app(load_config())
    lt = _load_script()

    async def go():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw",
                                         headers={"Authorization": "Bearer load-test-key-0123456789"}) as c:
                return await lt.run_load(c, users=4, seconds=1.0, max_p95_ms=2000)

    r = asyncio.run(go())
    assert r["requests"] > 20
    assert r["error_rate"] == 0 and r["rate_limited"] == 0
    assert r["passed"]


def test_alert_rules_are_well_formed():
    rules = yaml.safe_load((ROOT / "infra/prometheus/alerts.yml").read_text())["groups"][0]["rules"]
    runbook = (ROOT / "docs/OPERATIONS.md").read_text()
    anchors = {re.sub(r"[^a-z0-9 -]", "", h.lower()).strip().replace(" ", "-")
               for h in re.findall(r"^#+ (.+)$", runbook, flags=re.M)}
    metric_names = set(re.findall(r'"(atlas_gateway_[a-z_]+)"', (ROOT / "src/atlas/gateway/telemetry.py").read_text()))
    assert len(rules) >= 5
    for r in rules:
        assert {"alert", "expr", "labels", "annotations"} <= r.keys(), r
        assert r["annotations"]["runbook"].split("#")[1] in anchors, r["alert"]
        for m in re.findall(r"atlas_gateway_[a-z_]+", r["expr"]):
            base = re.sub(r"_(bucket|count|sum)$", "", m)
            assert base in metric_names or base.removesuffix("_total") in metric_names, (r["alert"], m)

    prom = yaml.safe_load((ROOT / "infra/prometheus/prometheus.yml").read_text())
    assert "/etc/prometheus/alerts.yml" in prom["rule_files"]
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert any(v.endswith(":/etc/prometheus/alerts.yml:ro") for v in compose["services"]["prometheus"]["volumes"])


def test_compose_ports_are_local_only():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name, svc in compose["services"].items():
        for p in svc.get("ports", []):
            assert str(p).startswith("127.0.0.1:"), (name, p)
