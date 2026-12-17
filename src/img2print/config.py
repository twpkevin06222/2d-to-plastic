"""Settings via pydantic-settings; all env vars prefixed IMG2PRINT_."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IMG2PRINT_")

    output_dir: Path = Path("./outputs")
    save_outputs: bool = False
    model_dir: Path = Path("~/.cache/img2print/models")
    vram_budget_gb: float = 28.0
    device: str = "cuda:0"
    max_upload_mb: int = 25
    generate_max_faces: int = 1_000_000
    print_target_faces: int = 300_000
    # Multi-view silhouette agreement (stages/consistency.py): IoU >= ok is "ok", >= check is
    # "check", below is "bad".
    consistency_ok: float = 0.85
    consistency_check: float = 0.70
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    # Stages whose models load at startup, e.g. "segment,generate"; within the VRAM budget.
    preload: str = ""

    @field_validator("output_dir", "model_dir")
    @classmethod
    def _expand_user(cls, v: Path) -> Path:
        return v.expanduser()


@lru_cache
def get_settings() -> Settings:
    return Settings()
