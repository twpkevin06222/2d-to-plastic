"""FastAPI application entry point."""

import importlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio.to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from img2print.api.routes import router
from img2print.api.schemas import OPENAPI_DEFS
from img2print.config import get_settings
from img2print.core import gpu
from img2print.core.logs import RequestLog, setup_logging
from img2print.core.models import model_manager

setup_logging()
log = logging.getLogger(__name__)

FRONTEND = Path(__file__).resolve().parents[3] / "frontend/dist"  # `npm run build` output
# IMG2PRINT_PRELOAD stage -> the adapters whose models it uses (importing one registers it)
PRELOAD = {
    "segment": ["img2print.adapters.sam3", "img2print.adapters.matting"],
    "generate": ["img2print.adapters.direct3d_s2"],
    "parts": ["img2print.adapters.p3sam"],
}


def preload_names(spec: str) -> list[str]:
    """Model names for a comma-separated list of stages; an unknown stage is an error."""
    stages = [x.strip() for x in spec.split(",") if x.strip()]
    if unknown := sorted(set(stages) - set(PRELOAD)):
        raise ValueError(f"IMG2PRINT_PRELOAD: unknown stage(s) {unknown}; use {sorted(PRELOAD)}")
    return [importlib.import_module(m).NAME for st in stages for m in PRELOAD[st]]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    names = preload_names(get_settings().preload)
    if names:
        loaded = await anyio.to_thread.run_sync(model_manager.preload, names)
        log.info("preloaded", extra={"models": loaded, "skipped": sorted(set(names) - set(loaded))})
    yield


app = FastAPI(title="img2print", lifespan=lifespan)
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
app.add_middleware(RequestLog)  # added last: outermost, so its id covers the whole request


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


# Last: a mount at "/" would shadow every route declared after it.
if (FRONTEND / "index.html").exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
