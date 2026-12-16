import httpx

from img2print.api.app import app
from img2print.core import gpu

FAKE = {
    "python": "3.12.0",
    "torch": "2.14.1+cu130",
    "cuda": "13.0",
    "gpu": {"name": "Fake GPU", "compute_capability": "sm_120", "vram_total_gb": 31.84},
}


async def test_health(monkeypatch) -> None:
    monkeypatch.setattr(gpu, "gpu_info", lambda: FAKE)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", **FAKE}
