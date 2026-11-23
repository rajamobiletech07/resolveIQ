"""LLM gateway: one call site for every node, with provider fallback, schema validation,
token/cost accounting and audit logging.

Fallback policy (per call):
  primary provider (e.g. OpenAI)
    -> schema/parse failure: retry on the same provider up to `llm.max_retries` times
    -> API error, timeout, rate limit, or provider not configured: next provider (e.g. Groq)
  all providers failed -> raise LLMUnavailable; the calling node applies its safe default
  (usually: route to L2 with the enrichment gathered so far), never an invented answer.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from resolveiq.config import Settings, is_placeholder
from resolveiq.llm import mock as mock_llm
from resolveiq.observability import tracing
from resolveiq.observability.audit import AuditLog

T = TypeVar("T", bound=BaseModel)
Tier = Literal["reasoning", "fast"]
API_KEY_ENV = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}
# provider errors that mean "the model produced invalid structured output" (worth a retry), e.g. Groq 400s
SCHEMA_ERROR_CODES = ("json_validate_failed", "tool_use_failed")
# Langfuse generation names (stable, verb-first; evaluators and dashboards target these)
GENERATION_NAMES = {"triage": "classify-ticket", "route": "decide-route", "resolve": "generate-guidance",
                    "escalate": "summarize-escalation", "clarify": "write-clarifying-questions",
                    "judge": "judge-resolution",
                    "extract_facts": "extract-store-facts"}


def is_rate_limit(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__} {exc}".lower()
    return status == 429 or "ratelimit" in text or "rate_limit" in text or "rate limit" in text


def retry_after_seconds(exc: Exception, default: float = 10.0) -> float:
    """Seconds to wait: retry-after header, else 'try again in 1m2.5s' in the message, else default."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", str(exc))
    if m and any(m.groups()):
        h, mi, sec, ms = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + sec + ms / 1000
    return default


class LLMUnavailable(RuntimeError):
    def __init__(self, task: str, attempts: list[dict[str, Any]]):
        self.attempts = attempts
        detail = "; ".join(f"{a['provider']}: {a['error']}" for a in attempts)
        super().__init__(f"All LLM providers failed for task '{task}': {detail}")


class SchemaError(RuntimeError):
    pass


@dataclass
class LLMResult:
    value: Any
    provider: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False
    attempts: list[dict[str, Any]] = field(default_factory=list)


class LLMGateway:
    def __init__(self, settings: Settings, audit: AuditLog | None = None):
        self.settings = settings
        self.audit = audit
        self._clients: dict[tuple[str, str], Any] = {}

    # ------------------------------------------------------------ status
    def provider_ready(self, name: str) -> tuple[bool, str]:
        cfg = self.settings.llm.providers.get(name)
        if cfg is None:
            return False, f"provider '{name}' is not defined in settings.yaml"
        if name == "mock":
            return True, "offline mock (rule-based)"
        key_env = API_KEY_ENV.get(name)
        if key_env and is_placeholder(os.getenv(key_env)):
            return False, f"{key_env} is not set in .env"
        if is_placeholder(cfg.models.reasoning) or is_placeholder(cfg.models.fast):
            return False, "model names are still placeholders in config/settings.yaml"
        return True, "configured"

    def status(self) -> list[dict[str, Any]]:
        rows = []
        for role, name in zip(("primary", "fallback"), self.settings.provider_chain()):
            ready, reason = self.provider_ready(name)
            cfg = self.settings.llm.providers.get(name)
            rows.append({"role": role, "provider": name, "ready": ready, "detail": reason,
                         "reasoning_model": cfg.models.reasoning if cfg else None,
                         "fast_model": cfg.models.fast if cfg else None})
        return rows

    # ------------------------------------------------------------ clients
    def _client(self, provider: str, model: str) -> Any:
        key = (provider, model)
        if key not in self._clients:
            timeout = self.settings.llm.timeout_s
            if provider == "openai":
                from langchain_openai import ChatOpenAI

                kwargs: dict[str, Any] = {"model": model, "timeout": timeout, "max_retries": 0}
                base_url = os.getenv("OPENAI_BASE_URL")
                if base_url and base_url.strip():
                    kwargs["base_url"] = base_url.strip()
                self._clients[key] = ChatOpenAI(**kwargs)
            elif provider == "groq":
                from langchain_groq import ChatGroq

                # reasoning_format="parsed": gpt-oss reasoning comes back separately (not mixed into the JSON) and
                # is recorded on the Langfuse generation, so traces show why the model decided what it did.
                self._clients[key] = ChatGroq(model=model, timeout=timeout, max_retries=0, reasoning_format="parsed")
            else:
                raise ValueError(f"Unknown provider {provider}")
        return self._clients[key]

    def _call_provider(self, provider: str, model: str, task: str, schema: type[T], system: str, user: str,
                       context: dict[str, Any], attempt_meta: dict[str, Any]) -> tuple[T, int, int]:
        gen_name = GENERATION_NAMES.get(task, task)
        if provider == "mock":
            try:
                value = mock_llm.run(task, schema, context)
                parsed = schema.model_validate(value.model_dump() if isinstance(value, BaseModel) else value)
            except Exception as exc:
                tracing.record_generation(gen_name, model=model, output=None, level="ERROR", status_message=repr(exc),
                                          messages=[{"role": "system", "content": system},
                                                    {"role": "user", "content": user}], metadata=attempt_meta)
                raise
            tracing.record_generation(gen_name, model=model, output=parsed.model_dump(), metadata=attempt_meta,
                                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return parsed, 0, 0
        cfg = self.settings.llm.providers[provider]
        # Langfuse LangChain integration. The CallbackHandler is attached to the chat model only (model-level
        # callbacks), not to the structured-output chain around it, so the trace gets exactly one `generation`
        # (named after the task, with model, tokens, cost and reasoning) nested under the active node observation,
        # without LangChain's parser/Runnable plumbing spans. model_copy keeps the cached HTTP client.
        chat = self._client(provider, model)
        callbacks = tracing.langchain_callbacks()
        if callbacks:
            chat = chat.model_copy(update={"callbacks": callbacks, "name": gen_name, "metadata": attempt_meta})
        llm = chat.with_structured_output(schema, method=cfg.structured_output_method, include_raw=True)
        out = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        raw, parsed, error = out.get("raw"), out.get("parsed"), out.get("parsing_error")
        usage = getattr(raw, "usage_metadata", None) or {}
        if parsed is None:
            raise SchemaError(f"structured output did not validate: {error}")
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    # ------------------------------------------------------------ main entry
    def structured(self, *, task: str, tier: Tier, schema: type[T], system: str, user: str,
                   context: dict[str, Any] | None = None, run_id: str = "adhoc",
                   ticket_id: str | None = None) -> LLMResult:
        context = context or {}
        attempts: list[dict[str, Any]] = []
        chain = self.settings.provider_chain()
        for idx, provider in enumerate(chain):
            ready, reason = self.provider_ready(provider)
            if not ready:
                attempts.append({"provider": provider, "error": f"not configured ({reason})"})
                continue
            cfg = self.settings.llm.providers[provider]
            model = getattr(cfg.models, tier)
            attempt, rate_waits = 0, 0
            while attempt <= self.settings.llm.max_retries:
                start = time.perf_counter()
                attempt_meta = {"provider": provider, "tier": tier, "attempt": attempt + 1,
                                "fallback": idx > 0, "provider_chain": ",".join(chain),
                                "earlier_failures": "; ".join(f"{a['provider']}: {a['error'][:120]}" for a in attempts)}
                try:
                    value, tin, tout = self._call_provider(provider, model, task, schema, system, user, context,
                                                           attempt_meta)
                except (SchemaError, ValidationError) as exc:
                    attempts.append({"provider": provider, "error": f"schema: {exc}"[:300]})
                    self._log(run_id, ticket_id, task, provider, model, "fail", start, payload=attempts[-1])
                    attempt += 1
                    continue  # retry same provider
                except Exception as exc:  # noqa: BLE001 - API/timeout/rate-limit -> next provider
                    wait = retry_after_seconds(exc) if is_rate_limit(exc) else None
                    if (wait is not None and rate_waits < self.settings.llm.rate_limit_retries
                            and wait <= self.settings.llm.rate_limit_max_wait_s):
                        # per-minute limit: honour retry-after and try the same provider again
                        self._log(run_id, ticket_id, task, provider, model, "rate_limited", start,
                                  payload={"wait_s": wait, "error": str(exc)[:200]})
                        time.sleep(wait)
                        rate_waits += 1
                        continue
                    attempts.append({"provider": provider, "error": f"{type(exc).__name__}: {exc}"[:300]})
                    self._log(run_id, ticket_id, task, provider, model, "fail", start, payload=attempts[-1])
                    if any(code in str(exc) for code in SCHEMA_ERROR_CODES):
                        attempt += 1
                        continue  # provider-side JSON/schema validation failure: retry like a parse error
                    break
                latency = (time.perf_counter() - start) * 1000
                price = cfg.price_per_million
                cost = tin * price.get("input", 0) / 1e6 + tout * price.get("output", 0) / 1e6
                fallback_used = idx > 0
                self._log(run_id, ticket_id, task, provider, model, "fallback" if fallback_used else "ok", start,
                          tokens_in=tin, tokens_out=tout, cost=cost,
                          payload={"tier": tier, "attempts_before": attempts} if attempts else {"tier": tier})
                return LLMResult(value=value, provider=provider, model=model, tokens_in=tin, tokens_out=tout,
                                 cost_usd=cost, latency_ms=latency, fallback_used=fallback_used, attempts=attempts)
        self._log(run_id, ticket_id, task, "none", "none", "fail", time.perf_counter(),
                  payload={"error": "all providers failed", "attempts": attempts})
        raise LLMUnavailable(task, attempts)

    def _log(self, run_id: str, ticket_id: str | None, task: str, provider: str, model: str, status: str,
             start: float, tokens_in: int = 0, tokens_out: int = 0, cost: float = 0.0, payload: Any = None) -> None:
        if self.audit:
            self.audit.event(run_id, f"llm:{task}", "llm", ticket_id=ticket_id, status=status,
                             duration_ms=(time.perf_counter() - start) * 1000, provider=provider, model=model,
                             tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost, payload=payload)
