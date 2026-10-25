"""Runtime configuration from environment variables, with safe defaults for local use."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None
    bundle_dir: Path = Path("artifacts/models")
    max_upload_bytes: int = 8 * 1024 * 1024
    max_batch: int = 16
    threads: int = 2
    history_size: int = 24
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            api_key=env.get("APP_API_KEY") or None,
            bundle_dir=Path(env.get("LUMEN_BUNDLE_DIR", "artifacts/models")),
            max_upload_bytes=int(env.get("LUMEN_MAX_UPLOAD_BYTES", str(8 * 1024 * 1024))),
            max_batch=int(env.get("LUMEN_MAX_BATCH", "16")),
            threads=int(env.get("LUMEN_THREADS", "2")),
            history_size=int(env.get("LUMEN_HISTORY_SIZE", "24")),
            log_level=env.get("LUMEN_LOG_LEVEL", "INFO"),
        )
