"""API-level tests through FastAPI's TestClient."""

from __future__ import annotations

import shutil
import tempfile

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client():
    state_dir = tempfile.mkdtemp(prefix="heads-api-")
    app = create_app(state_dir)
    with TestClient(app) as test_client:
        yield test_client
    shutil.rmtree(state_dir, ignore_errors=True)


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}


def test_step_and_switch_flow(client):
    state = client.get("/api/state").json()
    assert state["active_head"] == "color"

    r = client.post("/api/step", json={})
    assert r.status_code == 200
    assert r.json()["step"]["steps"] == 1

    r = client.post("/api/switch", json={"head": "material"})
    assert r.status_code == 200
    body = r.json()
    assert body["switch"]["ok"] is True
    assert body["state"]["active_head"] == "material"
    assert body["state"]["adam"]["resident_bytes"] == body["state"]["adam"]["state_bytes_per_head"]

    r = client.post("/api/step", json={})
    assert r.json()["step"]["steps"] == 1

    r = client.post("/api/switch", json={"head": "color"})
    body = r.json()
    assert body["state"]["heads"][0]["steps"] == 1
    assert body["state"]["heads"][0]["active"] is True


def test_step_on_idle_head_returns_409_with_state(client):
    r = client.post("/api/step", json={"head": "material"})
    assert r.status_code == 409
    assert "error" in r.json()
    assert r.json()["state"]["active_head"] == "color"


def test_switch_failure_returns_409_and_keeps_source(client, monkeypatch):
    trainer = client.app.state.trainer
    for _ in range(3):
        client.post("/api/step", json={})

    def boom(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(trainer.store, "save", boom)
    r = client.post("/api/switch", json={"head": "material"})
    assert r.status_code == 409
    body = r.json()
    assert body["state"]["active_head"] == "color"

    # After the failure the source can continue training.
    client.post("/api/step", json={})
    state = client.get("/api/state").json()
    assert state["heads"][0]["steps"] == 4
    assert state["last_switch"]["ok"] is False


def test_reset_clears_everything(client):
    client.post("/api/step", json={})
    client.post("/api/switch", json={"head": "material"})
    client.post("/api/step", json={})
    state = client.post("/api/reset", json={}).json()["state"]
    assert state["active_head"] == "color"
    assert all(h["steps"] == 0 for h in state["heads"])
    assert not any(h["state_on_disk"] for h in state["heads"])


def test_html_has_no_leftover_artifacts(client):
    html = client.get("/").text
    assert "f    </aside>" not in html
    assert "Adam 状态内存" in html
    assert "上次切换峰值" in html
