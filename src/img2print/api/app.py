"""FastAPI application entry point."""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from img2print.config import get_settings
from img2print.core import gpu
from img2print.core.models import model_manager

logging.basicConfig(level=get_settings().log_level.upper())

app = FastAPI(title="img2print")


class UnloadRequest(BaseModel):
    name: str | None = None  # None unloads every model


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", **gpu.gpu_info()}


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    return {**model_manager.status(), "vram": gpu.vram_info()}


@app.post("/api/models/unload")
def models_unload(req: UnloadRequest | None = None) -> dict[str, Any]:
    if req is None or req.name is None:
        model_manager.unload_all()
    else:
        try:
            model_manager.unload(req.name)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from None
    return models_status()
