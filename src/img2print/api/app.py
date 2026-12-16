"""FastAPI application entry point."""

from typing import Any

from fastapi import FastAPI

from img2print.core import gpu

app = FastAPI(title="img2print")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", **gpu.gpu_info()}
