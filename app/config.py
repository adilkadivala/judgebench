"""Runtime settings, read from environment variables (see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str | None = None

    # "live" calls Claude; "fake" uses deterministic stand-ins (tests, keyless CI, local demo).
    llm_mode: str = "live"

    # Models
    haiku_model: str = "claude-haiku-5-5"
    sonnet_model: str = "claude-sonnet-5-5"
    metric_judge_model: str = "claude-haiku-5-5"  # claim-level RAG metric judge (cheap, many calls)
    geval_judge_model: str = "claude-sonnet-5-5"  # rubric judge (fewer, harder calls)
    judge_effort: str = "low"

    # Storage
    data_dir: Path = ROOT / "var"
    golden_dir: Path = ROOT / "data"

    # Public-demo protection
    admin_key: str | None = None  # unrestricted (still under spend cap)
    demo_key: str | None = None  # limited runs: small item cap + tight rate limit
    demo_max_items: int = 8
    admin_max_items: int = 200
    runs_per_hour_demo: int = 3
    ask_per_minute: int = 5
    daily_spend_cap_usd: float = 1.00
    total_spend_cap_usd: float = 10.00
    max_concurrent_runs: int = 1

    # Online evals
    online_sample_rate: float = 0.25

    # Optional LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "evals-platform"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "evals.db"

    @property
    def fake(self) -> bool:
        return self.llm_mode == "fake"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
