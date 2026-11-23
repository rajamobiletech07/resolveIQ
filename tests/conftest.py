from __future__ import annotations

import os

import pytest

# Tests never send traces to Langfuse (keys in .env are for the app).
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

from resolveiq.config import load_settings
from resolveiq.engine import ResolveIQ


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rt")
    return load_settings(overrides={
        "llm.provider": "mock", "llm.fallback_provider": "none",
        "paths.platform_db": None, "retrieval.qdrant_mode": "embedded",
        "observability.itsm_db": str(tmp / "itsm.db"), "observability.audit_db": str(tmp / "audit.db"),
        "observability.checkpoint_db": str(tmp / "cp.db"),
        "memory.db": str(tmp / "memory.db"),
    })


@pytest.fixture(scope="session")
def engine(settings):
    return ResolveIQ(settings)


@pytest.fixture(scope="session")
def data(engine):
    return engine.svc.data
