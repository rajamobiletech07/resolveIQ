"""Langfuse tracing: export-time PII masking and safe no-op behaviour (no Langfuse server needed)."""
import json

from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

from resolveiq.observability import tracing


def _span(attrs: dict) -> tuple[OtelSpanIdentifier, OtelSpanData]:
    ident = OtelSpanIdentifier(trace_id="t" * 32, span_id="s" * 16)
    data = OtelSpanData(trace_id="t" * 32, span_id="s" * 16, parent_span_id=None, name="handle-ticket",
                        instrumentation_scope_name="langfuse-sdk", instrumentation_scope_version="5",
                        attributes=attrs, resource_attributes={})
    return ident, data


def test_mask_otel_spans_masks_pii_in_payloads():
    payload = json.dumps({"description": "Call me on +91-98765-43210", "submitted_by": "Maria Chen",
                          "date_opened": "2025-12-02T19:26:00+05:30", "asset_id": "PRN-0019-P2"})
    reply = json.dumps("Hi Lakshmi,\n\nYour issue has been escalated.")
    ident, data = _span({"langfuse.observation.input": payload, "langfuse.observation.output": reply,
                         "langfuse.observation.type": "agent"})
    result = tracing.mask_otel_spans(params=MaskOtelSpansParams(spans={ident: data}))
    patched = result.span_patches[ident].set_attributes
    masked_in = json.loads(patched["langfuse.observation.input"])
    assert masked_in["description"] == "Call me on [PHONE]"
    assert masked_in["submitted_by"] == "[REDACTED]"
    assert masked_in["date_opened"] == "2025-12-02T19:26:00+05:30"      # dates are not phone numbers
    assert masked_in["asset_id"] == "PRN-0019-P2"
    assert json.loads(patched["langfuse.observation.output"]).startswith("Hi [NAME],")
    assert "langfuse.observation.type" not in patched                     # non-payload attributes untouched


def test_mask_otel_spans_returns_none_when_nothing_to_mask():
    ident, data = _span({"langfuse.observation.input": json.dumps({"subject": "Printer offline"})})
    assert tracing.mask_otel_spans(params=MaskOtelSpansParams(spans={ident: data})) is None


def test_tracing_is_noop_without_client():
    assert not tracing.enabled()          # conftest sets LANGFUSE_TRACING_ENABLED=false
    with tracing.observation("anything", "agent", input={"x": 1}) as obs:
        obs.update(output={"y": 2})
    assert tracing.traced_call("lookup", "tool", {}, lambda: 42) == 42
    with tracing.trace_attributes(session_id="s", user_id="u"):
        pass
    assert tracing.langchain_callbacks() == []
    assert tracing.trace_url("abc") is None
