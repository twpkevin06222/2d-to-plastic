"""ModelManager: lazy load, LRU unload, VRAM budget."""

import gc
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from img2print.config import get_settings
from img2print.core.gpu import GIB

log = logging.getLogger(__name__)


@dataclass
class _Entry:
    loader: Callable[[], Any]
    est_vram_gb: float
    unloader: Callable[[Any], None] | None
    available: Callable[[], bool]
    model: Any = None
    actual_vram_gb: float | None = None


class ModelManager:
    """Keeps models resident until the next load would exceed the VRAM budget, then evicts LRU.

    Budgeting uses the registered estimates, not measured memory. Thread-safe: stages call get()
    from worker threads. Loads are serialised under the lock.
    """

    def __init__(self, budget_gb: float | None = None) -> None:
        self.budget_gb = get_settings().vram_budget_gb if budget_gb is None else budget_gb
        self._entries: dict[str, _Entry] = {}
        self._loaded: OrderedDict[str, None] = OrderedDict()  # least recently used first
        self._lock = threading.RLock()

    def register(
        self,
        name: str,
        loader: Callable[[], Any],
        est_vram_gb: float,
        unloader: Callable[[Any], None] | None = None,
        available: Callable[[], bool] = lambda: True,
    ) -> None:
        """unloader(model) runs before the manager drops its reference, e.g. to move it off-GPU.
        available() says whether it can load at all (an optional model's weights are present)."""
        with self._lock:
            if name in self._entries:
                raise ValueError(f"model {name!r} is already registered")
            self._entries[name] = _Entry(loader, est_vram_gb, unloader, available)

    def get(self, name: str) -> Any:
        with self._lock:
            entry = self._entry(name)
            if name in self._loaded:
                self._loaded.move_to_end(name)
                return entry.model
            self._make_room(entry.est_vram_gb)
            before = _allocated_gb()
            entry.model = entry.loader()
            after = _allocated_gb()
            entry.actual_vram_gb = None if before is None or after is None else after - before
            self._loaded[name] = None
            log.info("loaded %s (est %.1f GB, actual %s GB)", name, entry.est_vram_gb,
                     _fmt(entry.actual_vram_gb))  # fmt: skip
            return entry.model

    def preload(self, names: list[str]) -> list[str]:
        """Load the models in order while they fit the budget next to what is loaded; never
        evict. Returns the names loaded; the rest load on first use."""
        loaded = []
        with self._lock:
            for name in names:
                entry = self._entry(name)
                if name in self._loaded:
                    continue
                if self._loaded_est_gb() + entry.est_vram_gb > self.budget_gb:
                    log.warning(
                        "preload: skipped %s, over the %.1f GB budget", name, self.budget_gb
                    )
                    continue
                self.get(name)
                loaded.append(name)
        return loaded

    def unload(self, name: str) -> None:
        with self._lock:
            entry = self._entry(name)
            if name not in self._loaded:
                return
            if entry.unloader is not None:
                entry.unloader(entry.model)
            entry.model = None
            entry.actual_vram_gb = None
            del self._loaded[name]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.info("unloaded %s", name)

    def unload_all(self) -> None:
        with self._lock:
            for name in list(self._loaded):
                self.unload(name)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "budget_gb": self.budget_gb,
                "loaded_est_gb": self._loaded_est_gb(),
                "models": [
                    {
                        "name": name,
                        "loaded": name in self._loaded,
                        "available": e.available(),
                        "est_vram_gb": e.est_vram_gb,
                        "actual_vram_gb": _round(e.actual_vram_gb),
                    }
                    for name, e in self._entries.items()
                ],
            }

    def _entry(self, name: str) -> _Entry:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"unknown model {name!r}") from None

    def _loaded_est_gb(self) -> float:
        return sum(self._entries[n].est_vram_gb for n in self._loaded)

    def _make_room(self, need_gb: float) -> None:
        if need_gb > self.budget_gb:
            log.warning("model needs %.1f GB, over the %.1f GB budget", need_gb, self.budget_gb)
        while self._loaded and self._loaded_est_gb() + need_gb > self.budget_gb:
            self.unload(next(iter(self._loaded)))


def _allocated_gb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.memory_allocated(torch.device(get_settings().device)) / GIB


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 2)


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}"


# The app-wide instance; adapters register their models on it.
model_manager = ModelManager()
