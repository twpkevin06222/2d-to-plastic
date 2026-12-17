"""Optional save-to-output-folder. Write-only: nothing ever reads back from it."""

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from img2print.config import get_settings

RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


class OutputSaver:
    """Per-request saver: creates OUTPUT_DIR/<run_id>/ on first save, where run_id defaults
    to <YYYYmmdd-HHMMSS>_<uuid8>. Passing the same run_id from several stages puts their files
    in one folder (created if missing, never read).

    When disabled every method is a no-op.
    """

    def __init__(self, enabled: bool, root: Path, run_id: str | None = None) -> None:
        if run_id is not None and not re.fullmatch(RUN_ID_PATTERN, run_id):
            raise ValueError(f"run_id must match {RUN_ID_PATTERN}: {run_id!r}")
        self.enabled = enabled
        self._root = root
        self._run_id = run_id
        self._dir: Path | None = None

    @classmethod
    def for_request(cls, save_outputs: bool = False, run_id: str | None = None) -> "OutputSaver":
        """Enabled if the request asks for it or IMG2PRINT_SAVE_OUTPUTS is set."""
        s = get_settings()
        return cls(save_outputs or s.save_outputs, s.output_dir, run_id)

    @property
    def run_dir(self) -> Path | None:
        """The run folder, or None if nothing was saved; put this in the API response."""
        return self._dir

    def save_bytes(self, name: str, data: bytes) -> Path | None:
        if not self.enabled:
            return None
        rel = Path(name)
        if rel.is_absolute() or not rel.parts or any(p in ("", ".", "..") for p in rel.parts):
            raise ValueError(f"output name must be a relative path inside the run: {name!r}")
        if self._dir is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self._dir = self._root / (self._run_id or f"{stamp}_{uuid.uuid4().hex[:8]}")
            self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def save_json(self, name: str, obj: Any) -> Path | None:
        if not self.enabled:
            return None
        return self.save_bytes(name, json.dumps(obj, indent=2, default=str).encode())
