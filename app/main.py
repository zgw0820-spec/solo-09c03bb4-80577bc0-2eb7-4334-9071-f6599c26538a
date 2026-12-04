"""FastAPI application exposing the two-head training demo."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .engine import Trainer, TrainingError

STATIC_DIR = Path(__file__).parent / "static"


class HeadRequest(BaseModel):
    head: str | None = None


class SwitchRequest(BaseModel):
    head: str


class TrialRequest(BaseModel):
    # Exactly two candidate learning rates for the next Adam step.
    lrs: list[float]
    # Built-in dataset sample indices (0..N_SAMPLES-1) to compare on.
    sample_indices: list[int]


class TrialConfirmRequest(BaseModel):
    trial_id: str
    lr: float


def create_app(state_dir: str | None = None) -> FastAPI:
    state_dir = state_dir or os.environ.get("STATE_DIR", "/data/head_state")
    trainer = Trainer(state_dir)

    app = FastAPI(title="Dual-head linear classifier trainer")
    app.state.trainer = trainer

    @app.exception_handler(TrainingError)
    async def _training_error_handler(request: Request, exc: TrainingError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"error": str(exc), "state": exc.state or trainer.snapshot()},
        )

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return trainer.snapshot()

    @app.post("/api/step")
    async def step(req: HeadRequest) -> dict[str, Any]:
        result = trainer.step(req.head)
        return {"step": result, "state": trainer.snapshot()}

    @app.post("/api/switch")
    async def switch(req: SwitchRequest) -> dict[str, Any]:
        return trainer.switch(req.head)

    @app.post("/api/reset")
    async def reset() -> dict[str, Any]:
        return {"state": trainer.reset()}

    @app.post("/api/trials")
    async def create_trial(req: TrialRequest) -> dict[str, Any]:
        # Read-only: computes two one-step Adam candidates without training.
        trial = trainer.create_trial(req.lrs, req.sample_indices)
        return {"trial": trial, "state": trainer.snapshot()}

    @app.get("/api/trials/current")
    async def get_current_trial() -> dict[str, Any]:
        return {"trial": trainer.trial_as_dict(), "state": trainer.snapshot()}

    @app.post("/api/trials/confirm")
    async def confirm_trial(req: TrialConfirmRequest) -> dict[str, Any]:
        return trainer.confirm_trial(req.trial_id, req.lr)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
