"""Typed settings loaded from config/settings.yaml + .env.

Everything tunable (providers, model names, thresholds, paths) lives in YAML so the
same code runs the pilot, a new brand, or a new IT domain by changing configuration.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER_MARKERS = ("<", "REPLACE_ME")


def is_placeholder(value: str | None) -> bool:
    """True when a model name or key is empty or still a template placeholder."""
    if not value or not value.strip():
        return True
    return any(marker in value for marker in PLACEHOLDER_MARKERS)


class ProviderModels(BaseModel):
    reasoning: str
    fast: str


class ProviderConfig(BaseModel):
    models: ProviderModels
    structured_output_method: str = "function_calling"
    price_per_million: dict[str, float] = Field(default_factory=lambda: {"input": 0.0, "output": 0.0})


class LLMConfig(BaseModel):
    provider: str = "openai"
    fallback_provider: str = "groq"
    timeout_s: float = 60
    max_retries: int = 1
    rate_limit_retries: int = 0
    rate_limit_max_wait_s: float = 60
    providers: dict[str, ProviderConfig]


class RagasConfig(BaseModel):
    enabled: bool = True
    tier: str = "reasoning"
    max_tokens: int = 4096
    answer_relevancy_strictness: int = 3


class EvalConfig(BaseModel):
    provider: str = "openai"
    fallback_provider: str = "none"
    models: ProviderModels | None = None   # eval-only model names for `provider` (None = the provider's own)
    max_retries: int = 2
    rate_limit_retries: int = 6
    stop_after_consecutive_failures: int = 3
    concurrency: int = 3   # tickets in flight (agent runs stay serialized; RAGAS scoring overlaps)
    ragas: RagasConfig = Field(default_factory=RagasConfig)
    langfuse_dataset: str = "servewell-tickets"
    targets: dict[str, float] = Field(default_factory=dict)   # KPI targets in percent (higher is better)


class PathsConfig(BaseModel):
    dataset_dir: Path
    runtime_dir: Path
    platform_db: Path | None = None   # DuckDB file of the structured platform data; None = in-memory (tests)


class RetrievalConfig(BaseModel):
    qdrant_mode: str = "embedded"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "servewell_kb"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    top_k: int = 6
    prefetch_k: int = 25
    max_chunk_chars: int = 2400


class GuardrailConfig(BaseModel):
    confidence_threshold: float = 0.6
    min_grounded_steps: int = 2
    grounding_min_overlap: float = 0.15
    forbidden_action_terms: list[str] = Field(default_factory=list)


class PriorityConfig(BaseModel):
    max_shift: int = 1


class PilotConfig(BaseModel):
    deep_categories: list[str] = Field(default_factory=lambda: ["POS", "Printers", "Wi-Fi / Network", "Soft Serve",
                                                                 "Online Orders", "Kiosks"])
    deep_subcategories: list[str] = Field(default_factory=list)


class HITLConfig(BaseModel):
    approve_automations: bool = True
    approve_p1: bool = True
    review_low_confidence: bool = True
    review_outside_pilot: bool = True


class MemoryConfig(BaseModel):
    enabled: bool = True
    sources: list[str] = Field(default_factory=lambda: ["chat"])
    db: Path = Path("runtime/memory.db")
    ttl_days: float = 90
    repeat_issue_window_days: float = 7
    max_episodes: int = 3
    max_facts: int = 5
    min_fact_confidence: float = 0.7


class ObservabilityConfig(BaseModel):
    audit_db: Path
    itsm_db: Path
    checkpoint_db: Path
    langfuse: str = "auto"                     # auto (on when LANGFUSE_* keys are set) | off
    langfuse_environment: str = "development"  # LANGFUSE_TRACING_ENVIRONMENT env var overrides


class Settings(BaseModel):
    paths: PathsConfig
    llm: LLMConfig
    evals: EvalConfig = EvalConfig()
    retrieval: RetrievalConfig
    guardrails: GuardrailConfig
    priority: PriorityConfig = PriorityConfig()
    pilot: PilotConfig
    hitl: HITLConfig
    memory: MemoryConfig = MemoryConfig()
    observability: ObservabilityConfig

    # ---- convenience -------------------------------------------------------
    @property
    def dataset_dir(self) -> Path:
        return self.paths.dataset_dir

    @property
    def runtime_dir(self) -> Path:
        return self.paths.runtime_dir

    def provider_chain(self) -> list[str]:
        chain = [self.llm.provider]
        fb = self.llm.fallback_provider
        if fb and fb != "none" and fb not in chain:
            chain.append(fb)
        return chain


def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_settings(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    """Load settings. `overrides` is a shallow dict of dotted keys, e.g. {"llm.provider": "mock"}."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg_path = _resolve(path or os.getenv("RESOLVEIQ_SETTINGS", "config/settings.yaml"))
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text())

    env_provider = os.getenv("RESOLVEIQ_PROVIDER")
    env_fallback = os.getenv("RESOLVEIQ_FALLBACK_PROVIDER")
    if env_provider:
        raw["llm"]["provider"] = env_provider
    if env_fallback:
        raw["llm"]["fallback_provider"] = env_fallback
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value

    for key in ("dataset_dir", "runtime_dir", "platform_db"):
        if raw["paths"].get(key):
            raw["paths"][key] = _resolve(raw["paths"][key])
    for key in ("audit_db", "itsm_db", "checkpoint_db"):
        raw["observability"][key] = _resolve(raw["observability"][key])
    if "memory" in raw and raw["memory"].get("db"):
        raw["memory"]["db"] = _resolve(raw["memory"]["db"])

    settings = Settings.model_validate(raw)
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
