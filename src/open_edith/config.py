"""Configuration management for OpenEdith & OpenEvolve."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class OpenEdithConfig:
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("OPEN_EDITH_DATA_DIR", str(Path.home() / ".open-edith"))
        )
    )
    db_path: Path | None = None
    default_api_key: str = field(
        default_factory=lambda: os.environ.get("EVOLVE_API_KEY", "oe_dev_local_key")
    )
    require_auth: bool = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_REQUIRE_AUTH", "false").lower()
        in ("1", "true", "yes")
    )
    org_zdr_enabled: bool = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_ORG_ZDR", "false").lower()
        in ("1", "true", "yes")
    )
    # Pluggable decision backend: "hybrid" (fast calibrated zero-dep), "logprobs" (OpenAI/vLLM/SGLang/Ollama), "auto"
    decision_backend: str = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_BACKEND", "auto")
    )
    upstream_llm_base_url: str | None = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_LLM_BASE_URL")
    )
    upstream_llm_api_key: str | None = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    upstream_llm_model: str = field(
        default_factory=lambda: os.environ.get("OPEN_EDITH_LLM_MODEL", "gpt-4o-mini")
    )
    host: str = field(default_factory=lambda: os.environ.get("OPEN_EDITH_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("OPEN_EDITH_PORT", "8420")))

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if self.db_path is None:
            env_db = os.environ.get("OPEN_EDITH_DB_PATH")
            self.db_path = Path(env_db) if env_db else (self.data_dir / "open_edith.db")
        else:
            self.db_path = Path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
