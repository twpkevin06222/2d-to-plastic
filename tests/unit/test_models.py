import threading

import httpx
import pytest

from img2print.api import app as app_module
from img2print.core.models import ModelManager


def fake(mm: ModelManager, events: list[str], name: str, gb: float) -> None:
    def load() -> str:
        events.append(f"load {name}")
        return f"model-{name}"

    mm.register(name, load, gb, unloader=lambda m: events.append(f"unload {name}"))


def test_lru_eviction_respects_budget() -> None:
    mm, events = ModelManager(budget_gb=10), []
    for name in "abc":
        fake(mm, events, name, 4)

    assert mm.get("a") == "model-a"
    mm.get("b")
    mm.get("a")  # a is now most recent; b is LRU
    mm.get("c")  # 4 + 4 + 4 > 10: evict b only
    assert events == ["load a", "load b", "unload b", "load c"]
    mm.get("b")  # evicts a (LRU), not c
    assert events[-2:] == ["unload a", "load b"]

    status = mm.status()
    assert [m["name"] for m in status["models"] if m["loaded"]] == ["b", "c"]
    assert status["loaded_est_gb"] == 8
    assert all(m["actual_vram_gb"] is None for m in status["models"])  # no CUDA


def test_model_over_budget_evicts_everything_and_loads() -> None:
    mm, events = ModelManager(budget_gb=10), []
    fake(mm, events, "small", 2)
    fake(mm, events, "huge", 12)
    mm.get("small")
    mm.get("huge")
    assert events == ["load small", "unload small", "load huge"]


def test_unload_and_unknown_name() -> None:
    mm, events = ModelManager(budget_gb=10), []
    fake(mm, events, "a", 1)
    fake(mm, events, "b", 1)
    mm.get("a")
    mm.get("b")
    mm.unload("a")
    mm.unload("a")  # already unloaded: no-op
    mm.unload_all()
    assert events == ["load a", "load b", "unload a", "unload b"]
    with pytest.raises(KeyError):
        mm.get("nope")


def test_concurrent_get_loads_once() -> None:
    mm, events = ModelManager(budget_gb=10), []
    fake(mm, events, "a", 1)
    threads = [threading.Thread(target=mm.get, args=("a",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert events == ["load a"]


async def test_status_and_unload_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    mm, events = ModelManager(budget_gb=10), []
    fake(mm, events, "a", 3)
    mm.get("a")
    monkeypatch.setattr(app_module, "model_manager", mm)
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/models/status")
        assert r.json()["models"][0]["loaded"] is True
        assert r.json()["vram"] == {"available": False}
        assert (await client.post("/api/models/unload", json={"name": "x"})).status_code == 404
        r = await client.post("/api/models/unload", json={"name": "a"})
        assert r.json()["models"][0]["loaded"] is False
        r = await client.post("/api/models/unload")  # no body: unload all
        assert r.status_code == 200
    assert events == ["load a", "unload a"]
