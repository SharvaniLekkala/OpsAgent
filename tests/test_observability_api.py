"""Tests for OpsAgent 2.0 observability, Prometheus /metrics, RBAC API enforcement, and /v1 routes."""

import httpx
import pytest

from opsagent.api import app
from opsagent.metrics import METRICS


@pytest.fixture
def rbac_env(db_path, tmp_path, monkeypatch):
    METRICS.reset()
    monkeypatch.setenv("OPSAGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("OPSAGENT_CHECKPOINT_DB", str(tmp_path / "obs_ckpt.sqlite"))
    monkeypatch.setenv("OPSAGENT_EMPLOYEE_KEY", "emp-test-key")
    monkeypatch.setenv("OPSAGENT_MANAGER_KEY", "mgr-test-key")
    monkeypatch.setenv("OPSAGENT_ADMIN_KEY", "adm-test-key")
    monkeypatch.setenv("OPSAGENT_API_KEY", "legacy-admin-key")
    monkeypatch.setenv("OPSAGENT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    return {
        "employee": {"X-API-Key": "emp-test-key"},
        "manager": {"X-API-Key": "mgr-test-key"},
        "admin": {"X-API-Key": "adm-test-key"},
    }


@pytest.mark.asyncio
async def test_health_ready_metrics_and_v1_routes(rbac_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_ready = await client.get("/v1/health/ready")
        assert r_ready.status_code == 200
        body = r_ready.json()
        assert body["status"] == "ready"
        assert body["checks"]["duckdb"] is True
        assert body["checks"]["runbooks"] is True

        r_alarms = await client.get("/v1/alarms", headers=rbac_env["employee"])
        assert r_alarms.status_code == 200

        r_metrics = await client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "opsagent_requests_total" in r_metrics.text
        assert "opsagent_security_events_total" in r_metrics.text


@pytest.mark.asyncio
async def test_rbac_enforcement_on_api_endpoints(rbac_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # /me reflects role accurately
        r_me = await client.get("/v1/me", headers=rbac_env["employee"])
        assert r_me.status_code == 200
        assert r_me.json()["role"] == "employee"

        # Employee CANNOT view monitoring or switch LLM providers
        assert (await client.get("/v1/monitoring", headers=rbac_env["employee"])).status_code == 403
        assert (await client.get("/v1/audit-logs", headers=rbac_env["employee"])).status_code == 403
        assert (
            await client.post("/v1/providers/select", json={"provider": "ollama"}, headers=rbac_env["employee"])
        ).status_code == 403

        # Manager CAN view monitoring, CANNOT switch provider config
        r_mon = await client.get("/v1/monitoring", headers=rbac_env["manager"])
        assert r_mon.status_code == 200
        assert "application" in r_mon.json()
        assert "ai" in r_mon.json()
        assert "security" in r_mon.json()
        assert (
            await client.post("/v1/providers/select", json={"provider": "ollama"}, headers=rbac_env["manager"])
        ).status_code == 403

        # Admin CAN switch provider and invalid provider returns structured error envelope
        r_sel = await client.post("/v1/providers/select", json={"provider": "mock"}, headers=rbac_env["admin"])
        assert r_sel.status_code == 200
        assert r_sel.json()["active_provider"] == "mock"

        r_bad = await client.post("/v1/providers/select", json={"provider": "invalid"}, headers=rbac_env["admin"])
        assert r_bad.status_code == 400
        assert "error" in r_bad.json() and "detail" in r_bad.json()


@pytest.mark.asyncio
async def test_monitoring_records_security_events_and_no_secrets(rbac_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Trigger unauthorized access
        r_unauth = await client.get("/v1/alarms", headers={"X-API-Key": "bad-key-should-not-leak"})
        assert r_unauth.status_code == 401

        r_mon = await client.get("/v1/monitoring", headers=rbac_env["admin"])
        assert r_mon.status_code == 200
        raw = r_mon.text
        assert "bad-key-should-not-leak" not in raw
        assert r_mon.json()["security"]["unauthorized_tool_attempts"] >= 1
