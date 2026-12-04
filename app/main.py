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

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
