"""Atomic on-disk persistence for one head's optimizer state."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np


class StateLoadError(RuntimeError):
    """Raised when a persisted head state cannot be read back safely."""


class StateStore:
    """Stores a head's Adam moments and step count in an atomic ``.npz`` file."""

    _FORMAT_VERSION = 1

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, head: str) -> Path:
        return self.directory / f"head_{head}.npz"

    def exists(self, head: str) -> bool:
        return self.path_for(head).is_file()

    def save(
        self,
        head: str,
        *,
        m_w: np.ndarray,
        v_w: np.ndarray,
        m_b: np.ndarray,
        v_b: np.ndarray,
        steps: int,
    ) -> None:
        target = self.path_for(head)
        tmp = self.directory / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "wb") as handle:
                np.savez(
                    handle,
                    m_w=np.asarray(m_w, dtype=np.float64),
                    v_w=np.asarray(v_w, dtype=np.float64),
                    m_b=np.asarray(m_b, dtype=np.float64),
                    v_b=np.asarray(v_b, dtype=np.float64),
                    steps=np.asarray(steps, dtype=np.int64),
                    format_version=np.asarray(self._FORMAT_VERSION, dtype=np.int64),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            finally:
                raise

    def load(self, head: str) -> dict[str, object]:
        """Return the raw saved fields, or raise ``StateLoadError``.

        The file is opened and read completely while open, and NumPy is told
        not to unpickle anything.  Shape/version validation belongs to the
        caller, which knows the expected parameter shapes.
        """
        path = self.path_for(head)
        if not path.is_file():
            raise StateLoadError(f"{path.name} does not exist")
        try:
            with np.load(path, allow_pickle=False) as data:
                version = int(np.asarray(data["format_version"]).item())
                if version != self._FORMAT_VERSION:
                    raise StateLoadError(f"unsupported format version {version}")
                payload: dict[str, object] = {
                    "m_w": np.array(data["m_w"], dtype=np.float64, copy=True),
                    "v_w": np.array(data["v_w"], dtype=np.float64, copy=True),
                    "m_b": np.array(data["m_b"], dtype=np.float64, copy=True),
                    "v_b": np.array(data["v_b"], dtype=np.float64, copy=True),
                    "steps": int(np.asarray(data["steps"]).item()),
                }
        except StateLoadError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface every read failure
            raise StateLoadError(f"cannot read {path.name}: {exc}") from exc
        return payload

    def delete(self, head: str) -> None:
        self.path_for(head).unlink(missing_ok=True)

    def saved_steps(self, head: str) -> int | None:
        """Step count of the on-disk copy, or ``None`` if absent/unreadable.

        Used only for display so the UI can distinguish the live in-memory
        progress from the last persisted copy of an idle head.
        """
        try:
            with np.load(self.path_for(head), allow_pickle=False) as data:
                return int(np.asarray(data["steps"]).item())
        except Exception:  # noqa: BLE001 - display helper must never raise
            return None

    def clear(self) -> None:
        """Remove state files from a previous in-memory training session."""
        for path in self.directory.glob("head_*.npz"):
            path.unlink(missing_ok=True)
        for path in self.directory.glob(".*.tmp"):
            path.unlink(missing_ok=True)
