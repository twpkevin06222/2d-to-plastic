"""FastAPI application entry point."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from img2print.api.routes import router
from img2print.api.schemas import OPENAPI_DEFS
from img2print.config import get_settings
from img2print.core import gpu
from img2print.core.models import model_manager

logging.basicConfig(level=get_settings().log_level.upper())

app = FastAPI(title="img2print")
app.include_router(router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Export-Warnings", "X-Run-Dir"],
)


@app.middleware("http")
async def upload_limit(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Reject an oversized body before it is parsed; routes also check each file's size."""
    limit = (get_settings().max_upload_mb + 1) * 2**20  # +1 MB for the form fields
    if int(request.headers.get("content-length") or 0) > limit:
        return JSONResponse({"detail": "request body too large"}, status_code=413)
    return await call_next(request)


def openapi() -> dict[str, Any]:
    if app.openapi_schema is None:
        schema = FastAPI.openapi(app)
        schema.setdefault("components", {}).setdefault("schemas", {}).update(OPENAPI_DEFS)
    return app.openapi_schema  # type: ignore[return-value]  # set by FastAPI.openapi


app.openapi = openapi  # type: ignore[method-assign]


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
