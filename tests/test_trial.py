"""Tests for learning-rate trials: read-only what-if and one-shot confirm."""

from __future__ import annotations

import shutil
import tempfile

import numpy as np
import pytest

from app import engine as eng


@pytest.fixture()
def state_dir():
    path = tempfile.mkdtemp(prefix="heads-trial-")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def reference_step(trainer: eng.Trainer, head: str, lr: float):
    """Independent one-step Adam result built from the head's live state."""
    head_obj = trainer.heads[head]
    w = head_obj.weights.copy()
    b = head_obj.bias.copy()
    if head == trainer.active:
        src = trainer.active_state
        state = eng.AdamState(
            m_w=src.m_w.copy(), v_w=src.v_w.copy(),
            m_b=src.m_b.copy(), v_b=src.v_b.copy(), steps=src.steps,
        )
    else:
        payload = trainer.store.load(head)
        state = eng.AdamState(
            m_w=payload["m_w"].copy(), v_w=payload["v_w"].copy(),
            m_b=payload["m_b"].copy(), v_b=payload["v_b"].copy(),
            steps=payload["steps"],
        )
    _, gw, gb = eng.loss_and_gradients(eng.FEATURES, eng.LABELS[head], w, b)
    eng.adam_update(w, b, gw, gb, state, lr=lr)
    return w, b, state


def test_trial_does_not_mutate_live_state(state_dir):
    trainer = eng.Trainer(state_dir)
    for _ in range(3):
        trainer.step()
    live_w = trainer.heads["color"].weights.copy()
    live_b = trainer.heads["color"].bias.copy()
    live_m = trainer.active_state.m_w.copy()
    live_steps = trainer.active_state.steps

    out = trainer.create_trial([0.01, 0.2], [0, 1, 50])

    assert out["head"] == "color"
    assert out["base_steps"] == 3
    assert [p["lr"] for p in out["plans"]] == [0.01, 0.2]
    assert all(p["steps_after"] == 4 for p in out["plans"])
    # Live training state is untouched.
    assert np.array_equal(trainer.heads["color"].weights, live_w)
    assert np.array_equal(trainer.heads["color"].bias, live_b)
    assert np.array_equal(trainer.active_state.m_w, live_m)
    assert trainer.active_state.steps == live_steps
    assert trainer.head_steps["color"] == 3
    # Every sample reports the current class plus one class per plan.
    for row in out["samples"]:
        assert len(row["plan_class"]) == 2
        assert len(row["changed"]) == 2
        assert row["current_class"] == trainer.heads["color"].class_names[
            row["current_class_index"]
        ]


def test_trial_plans_match_independent_adam_at_each_lr(state_dir):
    trainer = eng.Trainer(state_dir)
    for _ in range(2):
        trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0, 7])
    trial = trainer.trial

    for plan, lr in zip(trial.plans, (0.01, 0.2)):
        exp_w, exp_b, exp_state = reference_step(trainer, "color", lr)
        assert np.array_equal(plan.weights, exp_w)
        assert np.array_equal(plan.bias, exp_b)
        assert np.array_equal(plan.adam.m_w, exp_state.m_w)
        assert np.array_equal(plan.adam.v_w, exp_state.v_w)
        assert np.array_equal(plan.adam.m_b, exp_state.m_b)
        assert np.array_equal(plan.adam.v_b, exp_state.v_b)
        assert plan.adam.steps == exp_state.steps == 3

    # Reported classes must equal argmax over the plan's own parameters.
    for sample in out["samples"]:
        idx = sample["index"]
        for k, plan in enumerate(trial.plans):
            pred = int(np.argmax(eng.FEATURES[idx] @ plan.weights + plan.bias))
            assert sample["plan_class_index"][k] == pred
            assert sample["changed"][k] == (pred != sample["current_class_index"])


def test_confirm_active_head_installs_exact_trial_outcome(state_dir):
    trainer = eng.Trainer(state_dir)
    for _ in range(3):
        trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0, 1])
    chosen = trainer.trial.plans[1]  # lr=0.2

    result = trainer.confirm_trial(out["id"], 0.2)

    assert result["confirmed"]["status"]["confirmed_lr"] == 0.2
    # A confirmed trial is a finished record, not a stale one.
    assert result["confirmed"]["status"]["stale"] is False
    assert result["confirmed"]["status"]["confirmable"] is False
    assert np.array_equal(trainer.heads["color"].weights, chosen.weights)
    assert np.array_equal(trainer.heads["color"].bias, chosen.bias)
    assert np.array_equal(trainer.active_state.m_w, chosen.adam.m_w)
    assert np.array_equal(trainer.active_state.v_w, chosen.adam.v_w)
    assert np.array_equal(trainer.active_state.m_b, chosen.adam.m_b)
    assert np.array_equal(trainer.active_state.v_b, chosen.adam.v_b)
    assert trainer.active_state.steps == 4
    assert trainer.head_steps["color"] == 4
    # The chosen learning rate applied only to that single step: the next
    # normal step must run at the engine's default lr on top of the confirmed
    # moments, producing exactly the reference default-lr continuation.
    exp_w, exp_b, exp_state = reference_step(trainer, "color", eng.ADAM_LR)
    trainer.step()
    assert trainer.active_state.steps == 5
    assert trainer.head_steps["color"] == 5
    assert np.array_equal(trainer.heads["color"].weights, exp_w)
    assert np.array_equal(trainer.heads["color"].bias, exp_b)
    assert np.array_equal(trainer.active_state.m_w, exp_state.m_w)
    assert np.array_equal(trainer.active_state.v_w, exp_state.v_w)


def test_repeated_confirm_is_rejected_and_trains_nothing_more(state_dir):
    trainer = eng.Trainer(state_dir)
    trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0])
    trainer.confirm_trial(out["id"], 0.01)
    weights_after_first = trainer.heads["color"].weights.copy()

    for lr in (0.01, 0.2):
        with pytest.raises(eng.TrainingError) as exc:
            trainer.confirm_trial(out["id"], lr)
        assert "不能重复确认" in str(exc.value)

    assert trainer.head_steps["color"] == 2
    assert np.array_equal(trainer.heads["color"].weights, weights_after_first)


def test_trial_goes_stale_after_same_head_trains(state_dir):
    trainer = eng.Trainer(state_dir)
    for _ in range(2):
        trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0])
    assert out["status"]["confirmable"] is True

    trainer.step()  # same head makes progress: base_steps no longer matches

    status = trainer._trial_status(trainer.trial)
    assert status["stale"] is True
    assert "过期" in status["reason"]
    with pytest.raises(eng.TrainingError) as exc:
        trainer.confirm_trial(out["id"], 0.01)
    assert "过期" in str(exc.value)
    assert trainer.head_steps["color"] == 3  # nothing extra trained


def test_switching_and_other_head_training_keep_trial_confirmable(state_dir):
    trainer = eng.Trainer(state_dir)
    trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0, 1])  # anchored on color
    trial_id = out["id"]

    trainer.switch("material")
    trainer.step()
    trainer.step()
    trainer.switch("color")

    status = trainer._trial_status(trainer.trial)
    assert status["stale"] is False
    # Confirming now still applies to color; material progress is untouched.
    material_steps = trainer.head_steps["material"]
    chosen = trainer.trial.plans[0]
    trainer.confirm_trial(trial_id, 0.01)
    assert trainer.active == "color"
    assert trainer.head_steps["color"] == chosen.adam.steps
    assert trainer.head_steps["material"] == material_steps
    assert np.array_equal(trainer.heads["color"].weights, chosen.weights)


def test_confirm_idle_head_does_not_switch_and_persists_adam(state_dir):
    trainer = eng.Trainer(state_dir)
    trainer.step()
    trainer.switch("material")
    trainer.step()
    trainer.step()
    out = trainer.create_trial([0.05, 0.5], [7, 99])
    trial = trainer.trial
    trainer.switch("color")  # material is now idle, state on disk at step 2

    result = trainer.confirm_trial(out["id"], 0.5)

    assert trainer.active == "color"
    assert trainer.active_state is not None  # color's state stays resident
    assert trainer.head_steps["material"] == 3
    assert trainer.store.saved_steps("material") == 3
    chosen = trial.plans[1]
    # Switching later restores exactly what the idle confirmation wrote.
    trainer.switch("material")
    assert np.array_equal(trainer.heads["material"].weights, chosen.weights)
    assert np.array_equal(trainer.heads["material"].bias, chosen.bias)
    assert np.array_equal(trainer.active_state.m_w, chosen.adam.m_w)
    assert np.array_equal(trainer.active_state.v_w, chosen.adam.v_w)
    assert trainer.active_state.steps == 3
    assert result["state"]["active_head"] == "color"


def test_idle_confirm_write_failure_rolls_back_progress(state_dir, monkeypatch):
    trainer = eng.Trainer(state_dir)
    trainer.step()
    trainer.switch("material")
    trainer.step()
    out = trainer.create_trial([0.05, 0.5], [7])
    trainer.switch("color")

    prev_w = trainer.heads["material"].weights.copy()
    prev_b = trainer.heads["material"].bias.copy()
    prev_steps = trainer.head_steps["material"]
    prev_disk_steps = trainer.store.saved_steps("material")

    def boom(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(trainer.store, "save", boom)
    with pytest.raises(eng.TrainingError) as exc:
        trainer.confirm_trial(out["id"], 0.5)
    assert "写盘失败" in str(exc.value)

    assert trainer.active == "color"
    assert trainer.head_steps["material"] == prev_steps
    assert np.array_equal(trainer.heads["material"].weights, prev_w)
    assert np.array_equal(trainer.heads["material"].bias, prev_b)
    assert trainer.store.saved_steps("material") == prev_disk_steps
    # The trial was not marked confirmed and can be confirmed after recovery.
    assert trainer.trial.confirmed is None
    monkeypatch.undo()
    trainer.confirm_trial(out["id"], 0.5)
    assert trainer.head_steps["material"] == prev_steps + 1


def test_reset_invalidates_pending_trial(state_dir):
    trainer = eng.Trainer(state_dir)
    trainer.step()
    out = trainer.create_trial([0.01, 0.2], [0])
    old_epoch = trainer.epoch

    trainer.reset()

    assert trainer.epoch == old_epoch + 1
    assert trainer.trial is None
    with pytest.raises(eng.TrainingError):
        trainer.confirm_trial(out["id"], 0.01)


def test_new_trial_replaces_previous_one(state_dir):
    trainer = eng.Trainer(state_dir)
    first = trainer.create_trial([0.01, 0.2], [0])
    second = trainer.create_trial([0.02, 0.3], [1])
    assert trainer.trial.id == second["id"]
    with pytest.raises(eng.TrainingError):
        trainer.confirm_trial(first["id"], 0.01)


def test_trial_input_validation(state_dir):
    trainer = eng.Trainer(state_dir)
    for bad_lrs in ([], [0.01], [0.01, -0.2], [0.01, 0.01]):
        with pytest.raises(eng.TrainingError):
            trainer.create_trial(bad_lrs, [0])
    for bad_idx in ([], [eng.N_SAMPLES], [-1], [1, 1]):
        with pytest.raises(eng.TrainingError):
            trainer.create_trial([0.01, 0.02], bad_idx)
    out = trainer.create_trial([0.01, 0.02], [0])
    with pytest.raises(eng.TrainingError):
        trainer.confirm_trial(out["id"], 0.9)
