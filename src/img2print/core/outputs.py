"""Optional save-to-output-folder. Write-only: nothing ever reads back from it."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from img2print.config import get_settings


class OutputSaver:
    """Per-request saver: creates OUTPUT_DIR/<YYYYmmdd-HHMMSS>_<uuid8>/ on first save.

    When disabled every method is a no-op.
    """

    def __init__(self, enabled: bool, root: Path) -> None:
        self.enabled = enabled
        self._root = root
        self._dir: Path | None = None

    @classmethod
    def for_request(cls, save_outputs: bool = False) -> "OutputSaver":
        """Enabled if the request asks for it or IMG2PRINT_SAVE_OUTPUTS is set."""
        s = get_settings()
        return cls(save_outputs or s.save_outputs, s.output_dir)

    @property
    def run_dir(self) -> Path | None:
        """The run folder, or None if nothing was saved; put this in the API response."""
        return self._dir

    def save_bytes(self, name: str, data: bytes) -> Path | None:
        if not self.enabled:
            return None
        if Path(name).name != name:
            raise ValueError(f"output name must be a plain file name: {name!r}")
        if self._dir is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self._dir = self._root / f"{stamp}_{uuid.uuid4().hex[:8]}"
            self._dir.mkdir(parents=True)
        path = self._dir / name
        path.write_bytes(data)
        return path

    def save_json(self, name: str, obj: Any) -> Path | None:
        if not self.enabled:
            return None
        return self.save_bytes(name, json.dumps(obj, indent=2, default=str).encode())
