"""Tests for the dual-head trainer: parity, switching, and failure recovery."""

from __future__ import annotations

import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

from app import engine as eng
from app.state_store import StateLoadError, StateStore

SHAPE_FOR = {name: (eng.FEATURE_DIM, len(eng.CLASS_NAMES[name])) for name in eng.Trainer.HEAD_ORDER}


class ReferenceTrainer:
    """Keeps *both* heads' Adam states in memory, never unloading.

    Ground truth for the rule "after switching back, weight updates must match
    training that never unloaded optimizer state".
    """

    def __init__(self) -> None:
        self.heads = {
            name: {
                "w": np.zeros(SHAPE_FOR[name], dtype=eng.DTYPE),
                "b": np.zeros(SHAPE_FOR[name][1], dtype=eng.DTYPE),
                "state": eng.AdamState.zeros(*SHAPE_FOR[name]),
                "steps": 0,
            }
            for name in eng.Trainer.HEAD_ORDER
        }
        self.active = "color"

    def switch(self, target: str) -> None:
        self.active = target

    def step(self) -> None:
        head = self.heads[self.active]
        _, gw, gb = eng.loss_and_gradients(eng.FEATURES, eng.LABELS[self.active], head["w"], head["b"])
        head["state"] = eng.adam_update(head["w"], head["b"], gw, gb, head["state"])
        head["steps"] = head["state"].steps

    def snapshot_head(self, name: str) -> tuple[np.ndarray, np.ndarray, eng.AdamState]:
        h = self.heads[name]
        return h["w"].copy(), h["b"].copy(), h["state"]


@pytest.fixture()
def state_dir():
    path = tempfile.mkdtemp(prefix="heads-")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def make_trainer(state_dir: str) -> eng.Trainer:
    return eng.Trainer(state_dir)


def assert_matches_reference(trainer: eng.Trainer, reference: ReferenceTrainer, head: str) -> None:
    ref_w, ref_b, ref_state = reference.snapshot_head(head)
    live = trainer.heads[head]
    assert np.array_equal(live.weights, ref_w), f"{head} weights diverged"
    assert np.array_equal(live.bias, ref_b), f"{head} bias diverged"
    assert trainer.head_steps[head] == ref_state.steps
    if trainer.active == head:
        assert trainer.active_state is not None
        for live_arr, ref_arr in [
            (trainer.active_state.m_w, ref_state.m_w),
            (trainer.active_state.v_w, ref_state.v_w),
            (trainer.active_state.m_b, ref_state.m_b),
            (trainer.active_state.v_b, ref_state.v_b),
        ]:
            assert np.array_equal(live_arr, ref_arr)


# ---------------------------------------------------------------------------
# Core parity
# ---------------------------------------------------------------------------
def test_round_trip_parity_with_uninterrupted_training(state_dir: str):
    """A → train, B → train, A → train matches a never-unloading trainer."""
    trainer = make_trainer(state_dir)
    reference = ReferenceTrainer()

    schedule = [
        ("color", 6),
        ("material", 5),
        ("color", 7),
        ("material", 4),
        ("color", 1),
        ("material", 2),
    ]
    current = "color"
    for target, n_steps in schedule:
        if target != current:
            trainer.switch(target)
            reference.switch(target)
            current = target
        for _ in range(n_steps):
            trainer.step()
            reference.step()
        assert_matches_reference(trainer, reference, target)


def test_only_active_head_holds_optimizer_state(state_dir: str):
    trainer = make_trainer(state_dir)
    for _ in range(4):
        trainer.step()
    trainer.switch("material")

    assert trainer.active == "material"
    assert trainer.active_state is not None
    # Exactly one AdamState object exists anywhere on the Trainer instance.
    resident = [v for v in vars(trainer).values() if isinstance(v, eng.AdamState)]
    assert resident == [trainer.active_state]
    # Peak admission is two states during the switch, resident is one after.
    assert trainer.last_switch.peak_bytes == 2 * trainer.active_state.nbytes
    assert trainer.snapshot()["adam"]["resident_bytes"] == trainer.active_state.nbytes


def test_switch_to_same_head_is_noop(state_dir: str):
    trainer = make_trainer(state_dir)
    trainer.step()
    before = trainer.snapshot()["heads"][0]["steps"]
    result = trainer.switch("color")
    assert result["switched"] is False
    assert trainer.head_steps["color"] == before
    assert not trainer.store.exists("color")  # no-op writes nothing


def test_unseen_target_starts_from_zero_state(state_dir: str):
    trainer = make_trainer(state_dir)
    for _ in range(3):
        trainer.step()
    trainer.switch("material")
    assert trainer.head_steps["material"] == 0
    assert trainer.active_state is not None
    assert not np.any(trainer.active_state.m_w)
    trainer.step()
    assert trainer.head_steps["material"] == 1


def test_step_on_idle_head_is_rejected(state_dir: str):
    trainer = make_trainer(state_dir)
    with pytest.raises(eng.TrainingError):
        trainer.step("material")
    assert trainer.head_steps["material"] == 0


def test_unknown_head_is_rejected(state_dir: str):
    trainer = make_trainer(state_dir)
    with pytest.raises(eng.TrainingError):
        trainer.switch("texture")
    assert trainer.active == "color"


def test_no_state_in_memory_for_idle_head_after_reload(state_dir: str):
    """A fresh Trainer over an existing dir starts clean (weights were reset)."""
    trainer = make_trainer(state_dir)
    for _ in range(3):
        trainer.step()
    trainer.switch("material")
    del trainer

    fresh = eng.Trainer(state_dir)
    assert fresh.active == "color"
    assert fresh.head_steps == {"color": 0, "material": 0}
    assert not fresh.store.exists("color") and not fresh.store.exists("material")


# ---------------------------------------------------------------------------
# Failure recovery: source save fails
# ---------------------------------------------------------------------------
def test_source_save_failure_keeps_source_training(state_dir: str, monkeypatch):
    trainer = make_trainer(state_dir)
    reference = ReferenceTrainer()
    for _ in range(5):
        trainer.step()
        reference.step()

    def boom(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(trainer.store, "save", boom)
    with pytest.raises(eng.TrainingError) as excinfo:
        trainer.switch("material")

    assert trainer.active == "color"
    assert "could not save" in str(excinfo.value)
    assert trainer.last_switch is not None and trainer.last_switch.ok is False
    assert_matches_reference(trainer, reference, "color")

    monkeypatch.undo()
    for _ in range(3):
        trainer.step()
        reference.step()
    assert_matches_reference(trainer, reference, "color")


# ---------------------------------------------------------------------------
# Failure recovery: target restore fails
# ---------------------------------------------------------------------------
def test_corrupt_trained_target_keeps_source_training(state_dir: str):
    trainer = make_trainer(state_dir)
    reference = ReferenceTrainer()

    for _ in range(4):
        trainer.step()
        reference.step()
    trainer.switch("material")
    reference.switch("material")
    for _ in range(3):
        trainer.step()
        reference.step()
    trainer.switch("color")  # saves material, restores color
    reference.switch("color")
    for _ in range(2):
        trainer.step()
        reference.step()

    material_path = trainer.store.path_for("material")
    assert material_path.is_file() and trainer.head_steps["material"] == 3
    material_path.write_bytes(b"\x00not-a-valid-npz\x00")

    with pytest.raises(eng.TrainingError) as excinfo:
        trainer.switch("material")

    assert trainer.active == "color"
    assert "could not restore" in str(excinfo.value)
    assert trainer.last_switch is not None and trainer.last_switch.ok is False
    assert_matches_reference(trainer, reference, "color")

    for _ in range(4):
        trainer.step()
        reference.step()
    assert_matches_reference(trainer, reference, "color")
    # The already-trained material head's step count survives the failure.
    assert trainer.head_steps["material"] == 3


def test_missing_trained_target_file_keeps_source_training(state_dir: str):
    trainer = make_trainer(state_dir)
    for _ in range(4):
        trainer.step()
    trainer.switch("material")
    trainer.step()
    trainer.switch("color")  # material state persisted
    assert trainer.store.exists("material")
    trainer.store.path_for("material").unlink()

    with pytest.raises(eng.TrainingError) as excinfo:
        trainer.switch("material")
    assert trainer.active == "color"
    assert "could not restore" in str(excinfo.value)

    # Source keeps training normally from its own saved progress (4 → 7).
    for _ in range(3):
        trainer.step()
    assert trainer.head_steps["color"] == 7


# ---------------------------------------------------------------------------
# Storage primitives
# ---------------------------------------------------------------------------
def test_state_file_round_trip_is_bit_exact(state_dir: str):
    store = StateStore(state_dir)
    rng = np.random.default_rng(0)
    m_w = rng.normal(size=(eng.FEATURE_DIM, 3))
    v_w = rng.normal(size=(eng.FEATURE_DIM, 3)) ** 2
    m_b = rng.normal(size=3)
    v_b = rng.normal(size=3) ** 2
    store.save("color", m_w=m_w, v_w=v_w, m_b=m_b, v_b=v_b, steps=17)
    payload = store.load("color")
    assert np.array_equal(payload["m_w"], m_w)
    assert np.array_equal(payload["v_w"], v_w)
    assert np.array_equal(payload["m_b"], m_b)
    assert np.array_equal(payload["v_b"], v_b)
    assert payload["steps"] == 17
    assert store.saved_steps("color") == 17


def test_failed_save_leaves_previous_file_intact(state_dir: str):
    store = StateStore(state_dir)
    shape = (eng.FEATURE_DIM, 3)
    zeros = np.zeros(shape)
    store.save("color", m_w=zeros, v_w=zeros, m_b=np.zeros(3), v_b=np.zeros(3), steps=11)

    with patch("app.state_store.np.savez", side_effect=OSError("boom")):
        with pytest.raises(OSError):
            store.save("color", m_w=zeros, v_w=zeros, m_b=np.zeros(3), v_b=np.zeros(3), steps=99)

    payload = store.load("color")
    assert payload["steps"] == 11  # previous good copy survived
    assert not list(store.path_for("color").parent.glob(".*.tmp"))


def test_shape_validation_rejects_wrong_state(state_dir: str):
    """A wrong-shaped state file makes the restore fail and keeps the source."""
    trainer = make_trainer(state_dir)
    for _ in range(3):
        trainer.step()
    trainer.switch("material")  # persists color with 3 steps

    # Overwrite color's file with a shape that cannot match (2 classes).
    store = StateStore(state_dir)
    store.save(
        "color",
        m_w=np.zeros((eng.FEATURE_DIM, 2)),
        v_w=np.zeros((eng.FEATURE_DIM, 2)),
        m_b=np.zeros(2),
        v_b=np.zeros(2),
        steps=3,
    )

    with pytest.raises(eng.TrainingError) as excinfo:
        trainer.switch("color")
    assert trainer.active == "material"
    assert "shape mismatch" in str(excinfo.value)
