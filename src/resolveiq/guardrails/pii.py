"""PII masking for logs and traces. The agent still sees full ticket data; only what is
persisted to the audit log / trace UI is masked."""
from __future__ import annotations

import json
import re
from typing import Any

# +91-98765-43210 · +1 415 555 0100 · 98765 43210 · 9876543210 — but NOT ISO dates/timestamps (2025-12-02T19:26)
PHONE_RE = re.compile(r"\+\d{1,3}[\s-]?\d{2,5}[\s-]?\d{3,5}(?:[\s-]?\d{2,5})?\b|\b\d{5}[\s-]\d{5}\b|\b\d{10}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
PII_KEYS = {"contact_phone", "submitted_by", "phone", "support_phone", "region_manager"}


def mask_text(text: str) -> str:
    if not text:
        return text
    text = CARD_RE.sub("[CARD]", text)
    text = EMAIL_RE.sub(lambda m: m.group(0) if m.group(0).endswith("@servewell.in") else "[EMAIL]", text)
    return PHONE_RE.sub("[PHONE]", text)


def mask_value(value: Any) -> Any:
    """Recursively mask a JSON-like payload."""
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k in PII_KEYS and v else mask_value(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_value(v) for v in value]
    if isinstance(value, str):
        return mask_text(value)
    return value


def masked_json(value: Any) -> str:
    return json.dumps(mask_value(value), default=str, ensure_ascii=False)
