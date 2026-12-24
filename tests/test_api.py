"""FastAPI endpoint tests using httpx ASGITransport."""

import asyncio

import httpx
import pytest

from opsagent.api import app


@pytest.fixture(scope="module", autouse=True)
def _warm_rag_index():
    """Pre-warm lazy embedding index once so SSE timing tests don't hit cold import lag."""
    from opsagent.rag import get_runbook_index

    get_runbook_index()


@pytest.fixture
def api_env(db_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPSAGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("OPSAGENT_CHECKPOINT_DB", str(tmp_path / "api_ckpt.sqlite"))
    monkeypatch.setenv("OPSAGENT_API_KEY", "test-secret-key")
    monkeypatch.setenv("OPSAGENT_LLM_PROVIDER", "mock")
    return {"X-API-Key": "test-secret-key"}


@pytest.mark.asyncio
async def test_health_and_auth(api_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Unauthorized request must fail
        r_unauth = await client.get("/alarms")
        assert r_unauth.status_code == 401

        # Authorized request succeeds
        r_alarms = await client.get("/alarms", headers=api_env)
        assert r_alarms.status_code == 200
        alarms = r_alarms.json()
        assert len(alarms) >= 30


@pytest.mark.asyncio
async def test_run_stream_and_approve_flow(api_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Start run for ALM-001
        r_start = await client.post("/runs", json={"alarm_id": "ALM-001", "diagnosis_mode": "hybrid"}, headers=api_env)
        assert r_start.status_code == 202
        run_id = r_start.json()["run_id"]

        # 2. Consume SSE stream until paused for approval
        events_seen = []
        async with client.stream("GET", f"/runs/{run_id}/stream", headers=api_env) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    events_seen.append(line.removeprefix("event: ").strip())

        assert "tool_call" in events_seen
        assert "runbook_section" in events_seen
        assert "diagnosis" in events_seen
        assert "run_paused" in events_seen

        # 3. Verify GET /runs/{id} shows awaiting_approval
        r_get = await client.get(f"/runs/{run_id}", headers=api_env)
        assert r_get.status_code == 200
        run_data = r_get.json()
        assert run_data["status"] == "awaiting_approval"
        assert run_data["work_order"] is not None
        assert run_data["work_order"]["approval_token"] is None

        # 4. Approve with edited title
        r_approve = await client.post(
            f"/runs/{run_id}/approve",
            json={"title": "Edited: Remediate Stuck Valve on AHU-1"},
            headers=api_env,
        )
        assert r_approve.status_code == 200
        approved_data = r_approve.json()
        assert approved_data["status"] == "work_order_created"
        assert approved_data["work_order"]["title"] == "Edited: Remediate Stuck Valve on AHU-1"
        wo_id = approved_data["execution_result"]["work_order_id"]

        # 5. Verify work order appears in GET /work-orders
        r_wos = await client.get("/work-orders", headers=api_env)
        assert r_wos.status_code == 200
        wo_ids = [w["work_order_id"] for w in r_wos.json()]
        assert wo_id in wo_ids


@pytest.mark.asyncio
async def test_run_reject_flow(api_env):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_start = await client.post("/runs", json={"alarm_id": "ALM-004", "diagnosis_mode": "hybrid"}, headers=api_env)
        assert r_start.status_code == 202
        run_id = r_start.json()["run_id"]

        # Wait briefly for background run to hit interrupt
        for _ in range(40):
            r_get = await client.get(f"/runs/{run_id}", headers=api_env)
            if r_get.json()["status"] == "awaiting_approval":
                break
            await asyncio.sleep(0.1)

        r_reject = await client.post(f"/runs/{run_id}/reject", headers=api_env)
        assert r_reject.status_code == 200
        assert r_reject.json()["status"] == "rejected_by_human"
        assert r_reject.json()["execution_result"] is None
