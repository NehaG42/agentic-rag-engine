"""Model & environment configuration with workspace .env fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def load_workspace_env(project_root: Path | None = None) -> None:
    root = project_root or Path.cwd()
    local_env = root / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)
    for parent in list(root.parents)[:3]:
        candidate = parent / ".env"
        if candidate.exists():
            load_dotenv(candidate, override=False)
            break


@dataclass(frozen=True)
class ModelProfile:
    alias: str
    model: str
    api_key: str
    base_url: str
    reasoning_effort: str = "low"
    input_cost_per_1m: float = 2.00
    output_cost_per_1m: float = 8.00

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000) * self.input_cost_per_1m
            + (output_tokens / 1_000_000) * self.output_cost_per_1m,
            6,
        )


def get_model_profile(alias: str = "primary") -> ModelProfile:
    load_workspace_env()
    norm = alias.strip().lower()
    if norm in ("primary", "frontier", "gpt", "luna"):
        return ModelProfile(
            alias="primary",
            model=os.getenv("PRIMARY_LLM_MODEL", "gpt-6-luna"),
            api_key=os.getenv("PRIMARY_LLM_API_KEY", ""),
            base_url=os.getenv("PRIMARY_LLM_BASE_URL", "https://api.openai.com/v1"),
            reasoning_effort=os.getenv("PRIMARY_LLM_REASONING_EFFORT", "low"),
            input_cost_per_1m=float(os.getenv("PRIMARY_INPUT_COST_PER_1M", "2.00")),
            output_cost_per_1m=float(os.getenv("PRIMARY_OUTPUT_COST_PER_1M", "8.00")),
        )
    if norm in ("secondary", "fast", "deepseek"):
        return ModelProfile(
            alias="secondary",
            model=os.getenv("SECONDARY_LLM_MODEL", "deepseek-v4-pro"),
            api_key=os.getenv("SECONDARY_LLM_API_KEY", ""),
            base_url=os.getenv("SECONDARY_LLM_BASE_URL", "https://api.deepseek.com/v1"),
            reasoning_effort=os.getenv("SECONDARY_LLM_REASONING_EFFORT", "low"),
            input_cost_per_1m=float(os.getenv("SECONDARY_INPUT_COST_PER_1M", "0.30")),
            output_cost_per_1m=float(os.getenv("SECONDARY_OUTPUT_COST_PER_1M", "1.20")),
        )
    raise ValueError(f"Unknown model alias: {alias}")


def get_cache_path() -> Path:
    load_workspace_env()
    return Path(os.getenv("RAG_CACHE_PATH", ".cache/rag_cache.sqlite"))
