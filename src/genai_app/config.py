"""Project paths and settings. Every setting can be overridden with a GENAI_* variable."""

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "index.json"
EVAL_DATASETS_DIR = PROJECT_ROOT / "evals" / "datasets"
EVAL_REPORTS_DIR = PROJECT_ROOT / "reports" / "evals"

# Also exports ANTHROPIC_API_KEY, which the SDK reads from the environment.
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GENAI_", extra="ignore")

    provider: Literal["anthropic", "fake"] = "anthropic"
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 64_000
    refusal_fallback: bool = True

    retrieval_top_k: int = 4
    agent_max_turns: int = 8
    agent_max_tokens: int = 200_000


def get_settings() -> Settings:
    return Settings()
