"""REST API used by the React frontend — runs against the session's mock engine and temp databases."""
import time

import pytest
from fastapi.testclient import TestClient

from resolveiq.api import runtime
from resolveiq.api.app import app

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def client(engine):
    saved = (runtime._base, dict(runtime._engines), runtime.default_provider)
    runtime._base, runtime._engines = engine.svc, {"mock": engine}
    runtime.default_provider = lambda: "mock"
    yield TestClient(app)          # no `with`: the lifespan warm-up is not needed here
    runtime._base, runtime._engines, runtime.default_provider = saved[0], saved[1], saved[2]


def test_health_and_status(client):
    assert client.get("/api/health").json()["ok"] is True
    s = client.get("/api/status").json()
    assert s["provider"] == "mock" and s["dataset"]["tickets"] > 200 and s["kb"]["chunks"] > 0
    assert len(client.get("/api/test-messages").json()) >= 15


def test_unknown_provider_rejected(client):
    assert client.post("/api/chat", json={"message": "hi", "provider": "nope"}).status_code == 422


def test_chat_approval_flow(client):
    r = client.post("/api/chat", json={"message": "The kitchen receipt printer PRN-0019-P2 is offline and not printing.",
                                       "session_id": "chat-pytest"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "awaiting_approval" and body["interrupt"]["reasons"]
    pending = client.get("/api/approvals").json()
    assert any(p["thread_id"] == body["thread_id"] for p in pending)
    done = client.post(f"/api/runs/{body['thread_id']}/resume", json={"approved": True, "reviewer": "pytest"}).json()
    assert done["status"] == "completed" and done["decision"]["approved"] is True and done["requester_message"]
    again = client.post(f"/api/runs/{body['thread_id']}/resume", json={"approved": True})
    assert again.status_code == 409


def test_clarification_returns_pending_text(client):
    body = client.post("/api/chat", json={"message": "Nothing is working. Something is wrong, not sure which device."}).json()
    assert body["route"] == "needs_clarification" and body["pending_text"]


def test_dataset_ticket_run_and_label(client):
    lst = client.get("/api/dataset/tickets", params={"category": "Printers", "kind": "labeled"}).json()
    assert lst["tickets"] and all(t["category"] == "Printers" for t in lst["tickets"])
    t = client.get("/api/dataset/tickets/INC-00068").json()
    assert t["label"]["correct_routing"]
    out = client.post("/api/tickets/run", json={"ticket": t["ticket"], "hitl_mode": "auto_approve"}).json()
    assert out["status"] == "completed" and out["route"] == "l1_guided"
    assert client.get(f"/api/runs/{out['thread_id']}").json()["route"] == "l1_guided"
    assert client.get("/api/dataset/tickets/NOPE").status_code == 404


def test_itsm_audit_memory_evals(client):
    assert isinstance(client.get("/api/itsm/tickets").json(), list)
    assert client.get("/api/itsm/secrets").status_code == 422
    runs = client.get("/api/audit/runs").json()
    assert runs["summary"]["runs"] >= 1
    assert isinstance(client.get("/api/memory/stores").json(), list)
    assert client.get("/api/evals/reports/..%2F..%2Fconfig").status_code == 404


def test_batch_job(client):
    job = client.post("/api/batch", json={"tickets": [{"subject": "Receipt printer PRN-0013-P1 paper jam"},
                                                      {"description": "My payroll is wrong this month"}]}).json()
    for _ in range(120):
        st = client.get(f"/api/batch/{job['job_id']}").json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "completed" and st["done"] == 2 and len(st["rows"]) == 2
