"""Langfuse tracing (Python SDK v5, OpenTelemetry-based), following the Langfuse skill's baseline:

* one trace per ticket run (`handle-ticket`) or approval resume (`resume-ticket`); runs of one chat conversation
  or one approval thread share a `session_id`; `user_id` = store id (no personal data)
* every graph node is an observation with the most specific type (agent / retriever / tool / guardrail / chain)
  and curated input/output — never a dump of the whole graph state
* real LLM calls go through Langfuse's LangChain `CallbackHandler` (model, tokens, cost captured automatically);
  offline `mock` calls are recorded as `generation` observations by hand
* PII is masked at export time with `mask_otel_spans` (fail-closed: if masking a span fails, its IO is dropped)
* human approvals and eval results are recorded as scores
Tracing is a no-op when Langfuse keys are missing, `observability.langfuse: off`, or LANGFUSE_TRACING_ENABLED=false.
Docs: https://langfuse.com/docs/observability/best-practices
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import contextmanager, nullcontext
from typing import Any, Iterator

from resolveiq import __version__
from resolveiq.config import Settings, is_placeholder
from resolveiq.guardrails.pii import mask_text, mask_value

log = logging.getLogger(__name__)
_lock = threading.Lock()
_client: Any = None
_initialised = False

# span attributes that carry user-visible payloads and therefore may contain PII
_PAYLOAD_PREFIXES = ("langfuse.observation.input", "langfuse.observation.output", "langfuse.observation.metadata",
                     "langfuse.trace.input", "langfuse.trace.output", "langfuse.trace.metadata", "gen_ai.")
_GREETING = re.compile(r"\b(Hi|Hello|Dear) [A-Z][a-z]+\b")


# ----------------------------------------------------------------------------- masking
def _mask_string(value: str) -> str:
    try:
        decoded = json.loads(value)
    except (ValueError, TypeError):
        return _GREETING.sub(r"\1 [NAME]", mask_text(value))
    masked = mask_value(decoded)
    if isinstance(masked, str):
        masked = _GREETING.sub(r"\1 [NAME]", masked)
    elif isinstance(masked, (dict, list)):
        masked = json.loads(_GREETING.sub(r"\1 [NAME]", json.dumps(masked, ensure_ascii=False)))
    return json.dumps(masked, ensure_ascii=False)


def mask_otel_spans(*, params: Any) -> Any:
    """Export-time PII masking (Langfuse `mask_otel_spans` hook). Fail-closed per span."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        keys = [k for k in span.attributes if k.startswith(_PAYLOAD_PREFIXES)]
        try:
            changed = {}
            for k in keys:
                v = span.attributes[k]
                if isinstance(v, str):
                    new = _mask_string(v)
                    if new != v:
                        changed[k] = new
            if changed:
                patches[identifier] = OtelSpanPatch(set_attributes=changed, delete_attributes=())
        except Exception:  # noqa: BLE001 - never export unmasked payloads
            patches[identifier] = OtelSpanPatch(set_attributes={"resolveiq.masking_failed": True},
                                                delete_attributes=tuple(keys))
    return MaskOtelSpansResult(span_patches=patches) if patches else None


# ----------------------------------------------------------------------------- client
def tracing_configured(settings: Settings) -> bool:
    if settings.observability.langfuse == "off":
        return False
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").lower() in ("false", "0", "no"):
        return False
    return not (is_placeholder(os.getenv("LANGFUSE_PUBLIC_KEY")) or is_placeholder(os.getenv("LANGFUSE_SECRET_KEY")))


def init(settings: Settings) -> Any:
    """Create the Langfuse singleton once (after .env is loaded by load_settings)."""
    global _client, _initialised
    with _lock:
        if _initialised:
            return _client
        _initialised = True
        if not tracing_configured(settings):
            return None
        try:
            from langfuse import Langfuse

            _client = Langfuse(
                environment=os.getenv("LANGFUSE_TRACING_ENVIRONMENT") or settings.observability.langfuse_environment,
                release=f"resolveiq@{__version__}",
                mask_otel_spans=mask_otel_spans,
            )
        except Exception as exc:  # noqa: BLE001 - tracing must never break the app
            log.warning("Langfuse disabled: %s", exc)
            _client = None
        return _client


def client() -> Any:
    return _client


def enabled() -> bool:
    return _client is not None


class _NoOp:
    trace_id = None
    id = None

    def update(self, **_: Any) -> "_NoOp":
        return self

    def score_trace(self, **_: Any) -> None:
        return None


NOOP = _NoOp()


@contextmanager
def observation(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Langfuse observation that becomes the active OTel context (children nest under it)."""
    if _client is None:
        yield NOOP
        return
    with _client.start_as_current_observation(as_type=as_type, name=name, **kwargs) as obs:
        yield obs


def traced_call(name: str, as_type: str, input: Any, fn: Any, output: Any = None) -> Any:
    """Run fn() inside a child observation (e.g. a data lookup as `tool`); `output` maps the result for the trace."""
    if _client is None:
        return fn()
    with _client.start_as_current_observation(as_type=as_type, name=name, input=input) as obs:
        result = fn()
        obs.update(output=output(result) if output else result)
    return result


def record_guardrail(result: dict[str, Any], checked: Any = None) -> None:
    """One `guardrail` observation per check; failed checks are WARNING-level so they are easy to filter."""
    if _client is None:
        return
    name = "check-" + result["name"].replace("_", "-")
    with _client.start_as_current_observation(as_type="guardrail", name=name, input=checked) as obs:
        obs.update(output={"passed": result["passed"], "detail": result.get("detail"), "action": result.get("action")},
                   **({} if result["passed"] else {"level": "WARNING", "status_message": result.get("detail", "")[:300]}))


def trace_attributes(**kwargs: Any) -> Any:
    """propagate_attributes(): user_id, session_id, tags, metadata, version, trace_name, environment."""
    if _client is None:
        return nullcontext()
    from langfuse import propagate_attributes

    clean = {k: v for k, v in kwargs.items() if v not in (None, "", [], {})}
    if "metadata" in clean:  # propagated metadata values must be short strings
        clean["metadata"] = {k: str(v)[:200] for k, v in clean["metadata"].items() if v is not None}
    return propagate_attributes(**clean)


def langchain_callbacks() -> list[Any]:
    """Fresh LangChain CallbackHandler; it nests under the currently active Langfuse observation."""
    if _client is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def record_generation(name: str, *, model: str, messages: list[dict[str, str]], output: Any,
                      metadata: dict[str, Any] | None = None, level: str | None = None,
                      status_message: str | None = None) -> None:
    """Manual generation (used for the offline mock provider, which has no LangChain call)."""
    if _client is None:
        return
    with _client.start_as_current_observation(as_type="generation", name=name, model=model, input=messages,
                                              metadata=metadata or {}) as gen:
        gen.update(output=output, usage_details={"input": 0, "output": 0},
                   **({"level": level, "status_message": status_message} if level else {}))


def score(trace_id: str | None, name: str, value: float | str, *, data_type: str, comment: str | None = None,
          metadata: dict[str, Any] | None = None) -> None:
    if _client is None or not trace_id:
        return
    try:
        _client.create_score(trace_id=trace_id, name=name, value=value, data_type=data_type, comment=comment,
                             metadata=metadata)
    except Exception as exc:  # noqa: BLE001
        log.warning("Langfuse score failed: %s", exc)


def trace_url(trace_id: str | None) -> str | None:
    if _client is None or not trace_id:
        return None
    try:
        return _client.get_trace_url(trace_id=trace_id)
    except Exception:  # noqa: BLE001
        return None


def flush() -> None:
    if _client is not None:
        _client.flush()


def shutdown() -> None:
    if _client is not None:
        _client.shutdown()
