"""API tests for the learning-rate trial endpoints."""

from __future__ import annotations

import shutil
import tempfile

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client():
    state_dir = tempfile.mkdtemp(prefix="heads-trial-api-")
    app = create_app(state_dir)
    with TestClient(app) as test_client:
        yield test_client
    shutil.rmtree(state_dir, ignore_errors=True)


def test_trial_flow_end_to_end(client):
    # Give color some progress first.
    for _ in range(2):
        client.post("/api/step", json={})

    r = client.post("/api/trials", json={"lrs": [0.01, 0.2], "sample_indices": [0, 1, 2]})
    assert r.status_code == 200
    body = r.json()
    trial = body["trial"]
    assert trial["head"] == "color"
    assert trial["base_steps"] == 2
    assert trial["status"]["confirmable"] is True
    assert [p["lr"] for p in trial["plans"]] == [0.01, 0.2]
    assert len(trial["samples"]) == 3
    # Trial created no training progress.
    assert body["state"]["heads"][0]["steps"] == 2

    # Current trial is retrievable and shows live classification per sample.
    r = client.get("/api/trials/current")
    assert r.status_code == 200
    assert r.json()["trial"]["id"] == trial["id"]

    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.2}
    )
    assert r.status_code == 200
    confirmed = r.json()["confirmed"]
    assert confirmed["status"]["confirmed_lr"] == 0.2
    assert r.json()["state"]["heads"][0]["steps"] == 3

    # Repeated confirmation (either plan) is rejected with 409.
    for lr in (0.2, 0.01):
        r = client.post(
            "/api/trials/confirm", json={"trial_id": trial["id"], "lr": lr}
        )
        assert r.status_code == 409
        assert "不能重复确认" in r.json()["error"]
    assert client.get("/api/state").json()["heads"][0]["steps"] == 3


def test_trial_rejected_inputs_return_409(client):
    r = client.post("/api/trials", json={"lrs": [0.01], "sample_indices": [0]})
    assert r.status_code == 409
    r = client.post("/api/trials", json={"lrs": [0.01, -0.2], "sample_indices": [0]})
    assert r.status_code == 409
    r = client.post("/api/trials", json={"lrs": [0.01, 0.01], "sample_indices": [0]})
    assert r.status_code == 409
    r = client.post("/api/trials", json={"lrs": [0.01, 0.02], "sample_indices": [999]})
    assert r.status_code == 409
    r = client.post("/api/trials", json={"lrs": [0.01, 0.02], "sample_indices": []})
    assert r.status_code == 409


def test_stale_trial_after_training_is_rejected(client):
    client.post("/api/step", json={})
    trial = client.post(
        "/api/trials", json={"lrs": [0.01, 0.2], "sample_indices": [0]}
    ).json()["trial"]
    client.post("/api/step", json={})

    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.01}
    )
    assert r.status_code == 409
    assert "过期" in r.json()["error"]
    # GET reflects the stale banner data without failing.
    cur = client.get("/api/trials/current").json()["trial"]
    assert cur["status"]["stale"] is True
    assert cur["status"]["confirmable"] is False


def test_switch_and_other_head_training_keep_trial_confirmable(client):
    client.post("/api/step", json={})  # color step 1
    trial = client.post(
        "/api/trials", json={"lrs": [0.01, 0.2], "sample_indices": [0, 5]}
    ).json()["trial"]

    client.post("/api/switch", json={"head": "material"})
    client.post("/api/step", json={})  # material step 1
    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.01}
    )
    assert r.status_code == 200
    body = r.json()
    # Idle-head confirmation does not switch: material stays active.
    assert body["state"]["active_head"] == "material"
    color = next(h for h in body["state"]["heads"] if h["name"] == "color")
    material = next(h for h in body["state"]["heads"] if h["name"] == "material")
    assert color["steps"] == 2 and material["steps"] == 1
    assert color["state_file_saved_steps"] == 2


def test_idle_confirm_write_failure_keeps_progress(client, monkeypatch):
    trainer = client.app.state.trainer
    client.post("/api/step", json={})
    client.post("/api/switch", json={"head": "material"})
    client.post("/api/step", json={})
    trial = client.post(
        "/api/trials", json={"lrs": [0.05, 0.5], "sample_indices": [7]}
    ).json()["trial"]
    client.post("/api/switch", json={"head": "color"})

    def boom(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(trainer.store, "save", boom)
    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.5}
    )
    assert r.status_code == 409
    assert "写盘失败" in r.json()["error"]
    state = r.json()["state"]
    material = next(h for h in state["heads"] if h["name"] == "material")
    assert material["steps"] == 1  # rolled back
    assert state["active_head"] == "color"

    # After recovery the same trial can still be confirmed once.
    monkeypatch.undo()
    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.5}
    )
    assert r.status_code == 200
    assert r.json()["confirmed"]["status"]["confirmed_lr"] == 0.5


def test_reset_clears_trial(client):
    client.post("/api/step", json={})
    trial = client.post(
        "/api/trials", json={"lrs": [0.01, 0.2], "sample_indices": [0]}
    ).json()["trial"]
    client.post("/api/reset", json={})
    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.01}
    )
    assert r.status_code == 409
    assert client.get("/api/trials/current").json()["trial"] is None


def test_unknown_trial_id_and_foreign_lr_are_rejected(client):
    trial = client.post(
        "/api/trials", json={"lrs": [0.01, 0.2], "sample_indices": [0]}
    ).json()["trial"]
    r = client.post(
        "/api/trials/confirm", json={"trial_id": "nope", "lr": 0.01}
    )
    assert r.status_code == 409
    r = client.post(
        "/api/trials/confirm", json={"trial_id": trial["id"], "lr": 0.9}
    )
    assert r.status_code == 409
