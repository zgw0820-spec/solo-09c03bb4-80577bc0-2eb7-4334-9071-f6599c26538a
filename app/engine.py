"""Deterministic NumPy training engine with two linear softmax heads.

Both heads see the same feature matrix ``X`` but predict different label sets
(``color`` and ``material``).  Each head owns its weights and its own Adam
state ``(m, v, step)``.

Only the active head's Adam state is allowed to live in memory.  Before a
switch the source head's Adam state is written to disk; the target head's
state is read back only after the write succeeded.  If either side fails, the
switch is aborted and the source head keeps training from its in-memory
state, which was never mutated.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .state_store import StateLoadError, StateStore

FEATURE_DIM = 64
N_SAMPLES = 192
ADAM_LR = 0.05
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
DTYPE = np.float64


class TrainingError(RuntimeError):
    """A rejected training/switch operation; carries the live state payload."""

    def __init__(self, message: str, *, state: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.state = state


@dataclass
class Head:
    name: str
    display_name: str
    class_names: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    accuracy: float = 0.0


@dataclass
class AdamState:
    """Optimizer moments for exactly one head."""

    m_w: np.ndarray
    v_w: np.ndarray
    m_b: np.ndarray
    v_b: np.ndarray
    steps: int = 0

    @classmethod
    def zeros(cls, feature_dim: int, classes: int) -> "AdamState":
        return cls(
            m_w=np.zeros((feature_dim, classes), dtype=DTYPE),
            v_w=np.zeros((feature_dim, classes), dtype=DTYPE),
            m_b=np.zeros(classes, dtype=DTYPE),
            v_b=np.zeros(classes, dtype=DTYPE),
        )

    @staticmethod
    def bytes_for(feature_dim: int, classes: int) -> int:
        """Bytes Adam would occupy for this head, without allocating the arrays."""
        return int(
            2 * feature_dim * classes * np.dtype(DTYPE).itemsize
            + 2 * classes * np.dtype(DTYPE).itemsize
            + np.dtype(np.int64).itemsize
        )

    @property
    def nbytes(self) -> int:
        arrays = (self.m_w, self.v_w, self.m_b, self.v_b)
        return int(sum(a.nbytes for a in arrays) + np.asarray(self.steps, dtype=np.int64).nbytes)


@dataclass
class SwitchRecord:
    source: str | None
    target: str | None
    ok: bool
    peak_bytes: int
    resident_before_bytes: int
    resident_after_bytes: int
    error: str | None = None
    at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "ok": self.ok,
            "peak_bytes": self.peak_bytes,
            "resident_before_bytes": self.resident_before_bytes,
            "resident_after_bytes": self.resident_after_bytes,
            "error": self.error,
            "at": self.at,
        }


def build_dataset() -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, tuple[str, ...]]]:
    """Return fixed features and labels shared by every engine instance."""
    rng = np.random.default_rng(20261203)

    # Correlated, normalized feature blocks make both tasks non-trivial but
    # linearly separable.
    base = rng.normal(size=(N_SAMPLES, FEATURE_DIM // 4))
    mix = rng.normal(size=(FEATURE_DIM // 4, FEATURE_DIM))
    features = base @ mix
    features += 0.15 * rng.normal(size=features.shape)
    features /= np.linalg.norm(features, axis=1, keepdims=True)

    color_names = ("red", "green", "blue")
    material_names = ("metal", "wood", "plastic")

    color_w = rng.normal(scale=1.2, size=(FEATURE_DIM, len(color_names)))
    material_w = rng.normal(scale=1.2, size=(FEATURE_DIM, len(material_names)))

    color_logits = features @ color_w + rng.normal(scale=0.35, size=(N_SAMPLES, len(color_names)))
    material_logits = features @ material_w + rng.normal(
        scale=0.35, size=(N_SAMPLES, len(material_names))
    )
    labels = {
        "color": np.argmax(color_logits, axis=1).astype(np.int64),
        "material": np.argmax(material_logits, axis=1).astype(np.int64),
    }
    class_names = {"color": color_names, "material": material_names}
    return features, labels, class_names


FEATURES, LABELS, CLASS_NAMES = build_dataset()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def loss_and_gradients(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    n = features.shape[0]
    logits = features @ weights + bias
    probs = softmax(logits)
    loss = float(-np.mean(np.log(probs[np.arange(n), labels] + 1e-12)))
    grad_logits = probs.copy()
    grad_logits[np.arange(n), labels] -= 1.0
    grad_logits /= n
    grad_w = features.T @ grad_logits
    grad_b = grad_logits.sum(axis=0)
    return loss, grad_w, grad_b


def adam_update(
    weights: np.ndarray,
    bias: np.ndarray,
    grad_w: np.ndarray,
    grad_b: np.ndarray,
    state: AdamState,
    lr: float = ADAM_LR,
    beta1: float = ADAM_BETA1,
    beta2: float = ADAM_BETA2,
    eps: float = ADAM_EPS,
) -> AdamState:
    """Apply one Adam step in place and return the incremented state.

    This exact function is used by both the switch-aware engine and the
    reference trainer in tests, so any divergence comes from state
    save/restore, not from optimizer math.
    """
    state.steps += 1
    t = state.steps
    state.m_w = beta1 * state.m_w + (1.0 - beta1) * grad_w
    state.v_w = beta2 * state.v_w + (1.0 - beta2) * np.square(grad_w)
    state.m_b = beta1 * state.m_b + (1.0 - beta1) * grad_b
    state.v_b = beta2 * state.v_b + (1.0 - beta2) * np.square(grad_b)

    bias_correction1 = 1.0 - beta1**t
    bias_correction2 = 1.0 - beta2**t
    step_size = lr / bias_correction1

    weights -= step_size * state.m_w / (np.sqrt(state.v_w / bias_correction2) + eps)
    bias -= step_size * state.m_b / (np.sqrt(state.v_b / bias_correction2) + eps)
    return state


class Trainer:
    """Alternating training over two heads with a single resident Adam state."""

    HEAD_ORDER = ("color", "material")

    def __init__(self, state_dir: str, *, clear_stale: bool = True) -> None:
        self.store = StateStore(state_dir)
        if clear_stale:
            # Weights are not persisted, so optimizer state from a previous
            # process would refer to different weights and must be discarded.
            self.store.clear()
        self.lock = threading.RLock()
        self.features = FEATURES
        self.labels = LABELS
        self._reset_heads()
        self.last_switch: SwitchRecord | None = None

    def _reset_heads(self) -> None:
        self.heads: dict[str, Head] = {}
        for name in self.HEAD_ORDER:
            classes = len(CLASS_NAMES[name])
            self.heads[name] = Head(
                name=name,
                display_name=name.capitalize(),
                class_names=CLASS_NAMES[name],
                weights=np.zeros((FEATURE_DIM, classes), dtype=DTYPE),
                bias=np.zeros(classes, dtype=DTYPE),
            )
        self.active = "color"
        self.active_state: AdamState | None = self._fresh_state("color")
        self.head_steps = {name: 0 for name in self.HEAD_ORDER}

    def _fresh_state(self, head: str) -> AdamState:
        classes = len(CLASS_NAMES[head])
        return AdamState.zeros(FEATURE_DIM, classes)

    def _refresh_accuracy(self, head: str) -> None:
        logits = self.features @ self.heads[head].weights + self.heads[head].bias
        pred = np.argmax(logits, axis=1)
        self.heads[head].accuracy = float(np.mean(pred == self.labels[head]))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def step(self, head: str | None = None) -> dict[str, Any]:
        with self.lock:
            if head is not None and head != self.active:
                raise TrainingError(
                    f"head '{head}' is not active; switch to it before training",
                    state=self.snapshot(),
                )
            if self.active_state is None:
                # Defensive invariant check: the active state must be resident.
                raise TrainingError("active head has no resident Adam state", state=self.snapshot())

            name = self.active
            current = self.heads[name]
            loss, grad_w, grad_b = loss_and_gradients(
                self.features, self.labels[name], current.weights, current.bias
            )
            self.active_state = adam_update(
                current.weights, current.bias, grad_w, grad_b, self.active_state
            )
            self.head_steps[name] = self.active_state.steps
            self._refresh_accuracy(name)
            return {
                "head": name,
                "loss": loss,
                "steps": self.head_steps[name],
                "accuracy": current.accuracy,
                "resident_bytes": self.active_state.nbytes,
            }

    # ------------------------------------------------------------------
    # Switching with exactly one resident optimizer state
    # ------------------------------------------------------------------
    def switch(self, target: str) -> dict[str, Any]:
        with self.lock:
            if target not in self.heads:
                raise TrainingError(f"unknown head '{target}'", state=self.snapshot())
            if target == self.active:
                record = SwitchRecord(
                    source=self.active,
                    target=target,
                    ok=True,
                    peak_bytes=self.active_state.nbytes if self.active_state else 0,
                    resident_before_bytes=self.active_state.nbytes if self.active_state else 0,
                    resident_after_bytes=self.active_state.nbytes if self.active_state else 0,
                )
                self.last_switch = record
                return {"switched": False, "switch": record.as_dict(), "state": self.snapshot()}

            source = self.active
            source_state = self.active_state
            if source_state is None:
                raise TrainingError("active head has no resident Adam state", state=self.snapshot())
            before = source_state.nbytes

            # 1) Persist the source first.  On failure nothing is mutated and
            #    the source keeps its in-memory optimizer state.
            try:
                self.store.save(
                    source,
                    m_w=source_state.m_w,
                    v_w=source_state.v_w,
                    m_b=source_state.m_b,
                    v_b=source_state.v_b,
                    steps=source_state.steps,
                )
            except Exception as exc:  # noqa: BLE001 - any IO failure aborts the switch
                record = SwitchRecord(
                    source=source,
                    target=target,
                    ok=False,
                    peak_bytes=before,
                    resident_before_bytes=before,
                    resident_after_bytes=before,
                    error=f"could not save '{source}' state: {exc}",
                )
                self.last_switch = record
                raise TrainingError(record.error or "switch failed", state=self.snapshot()) from exc

            # 2) Restore the target.  Only heads that previously trained have
            #    an authoritative state on disk; a trained target that cannot
            #    be read back aborts the switch before the source is dropped.
            target_steps = self.head_steps[target]
            try:
                if target_steps > 0:
                    target_state = self._load_state(target)
                else:
                    target_state = self._fresh_state(target)
            except Exception as exc:  # noqa: BLE001 - corrupt/missing state aborts
                record = SwitchRecord(
                    source=source,
                    target=target,
                    ok=False,
                    peak_bytes=before,
                    resident_before_bytes=before,
                    resident_after_bytes=before,
                    error=f"could not restore '{target}' state: {exc}",
                )
                self.last_switch = record
                raise TrainingError(record.error or "switch failed", state=self.snapshot()) from exc

            # 3) Commit atomically: target becomes resident, source reference is
            #    dropped.  Peak is measured while both states were alive.
            after = target_state.nbytes
            self.active_state = target_state
            self.active = target
            peak = max(before + after, before, after)
            # Drop the source state after measuring the peak.
            source_state = None
            record = SwitchRecord(
                source=source,
                target=target,
                ok=True,
                peak_bytes=peak,
                resident_before_bytes=before,
                resident_after_bytes=after,
            )
            self.last_switch = record
            self._refresh_accuracy(target)
            return {"switched": True, "switch": record.as_dict(), "state": self.snapshot()}

    def _load_state(self, head: str) -> AdamState:
        payload = self.store.load(head)
        m_w = payload["m_w"]
        v_w = payload["v_w"]
        m_b = payload["m_b"]
        v_b = payload["v_b"]
        steps = payload["steps"]
        assert isinstance(m_w, np.ndarray) and isinstance(v_w, np.ndarray)
        assert isinstance(m_b, np.ndarray) and isinstance(v_b, np.ndarray)
        assert isinstance(steps, int)
        expected_w = self.heads[head].weights.shape
        expected_b = self.heads[head].bias.shape
        if m_w.shape != expected_w or v_w.shape != expected_w:
            raise StateLoadError(f"weight moment shape mismatch for '{head}'")
        if m_b.shape != expected_b or v_b.shape != expected_b:
            raise StateLoadError(f"bias moment shape mismatch for '{head}'")
        if steps != self.head_steps[head]:
            raise StateLoadError(
                f"step counter mismatch for '{head}': disk={steps}, memory={self.head_steps[head]}"
            )
        return AdamState(m_w=m_w, v_w=v_w, m_b=m_b, v_b=v_b, steps=steps)

    # ------------------------------------------------------------------
    # Views / maintenance
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            heads: list[dict[str, Any]] = []
            for name in self.HEAD_ORDER:
                head = self.heads[name]
                trained = self.head_steps[name] > 0
                heads.append(
                    {
                        "name": name,
                        "display_name": head.display_name,
                        "class_names": list(head.class_names),
                        "steps": self.head_steps[name],
                        "trained": trained,
                        "accuracy": head.accuracy,
                        "active": name == self.active,
                        "adam_state_resident": name == self.active,
                        "state_file": self.store.path_for(name).name,
                        "state_on_disk": self.store.exists(name),
                        "state_file_saved_steps": self.store.saved_steps(name),
                        "state_file_bytes": (
                            self.store.path_for(name).stat().st_size
                            if self.store.exists(name)
                            else 0
                        ),
                        "adam_state_bytes": AdamState.bytes_for(
                            FEATURE_DIM, len(head.class_names)
                        ),
                    }
                )
            resident = self.active_state.nbytes if self.active_state is not None else 0
            bytes_per_head = AdamState.bytes_for(FEATURE_DIM, len(self.heads[self.active].class_names))
            return {
                "active_head": self.active,
                "heads": heads,
                "adam": {
                    "lr": ADAM_LR,
                    "beta1": ADAM_BETA1,
                    "beta2": ADAM_BETA2,
                    "eps": ADAM_EPS,
                    "resident_bytes": resident,
                    "state_bytes_per_head": bytes_per_head,
                    "idle_state_bytes": bytes_per_head * (len(self.HEAD_ORDER) - 1),
                },
                "feature_dim": FEATURE_DIM,
                "n_samples": N_SAMPLES,
                "last_switch": self.last_switch.as_dict() if self.last_switch else None,
            }

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.store.clear()
            self._reset_heads()
            self._refresh_accuracy("color")
            self._refresh_accuracy("material")
            self.last_switch = None
            return self.snapshot()


