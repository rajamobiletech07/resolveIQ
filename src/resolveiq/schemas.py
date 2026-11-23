"""Pydantic contracts shared by every node. LLM outputs are validated against these schemas,
which is itself the first output guardrail (no free-form text reaches the ITSM)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Route = Literal["l1_self_service", "l1_guided", "l2_escalation", "needs_clarification", "non_it"]
ROUTES: tuple[str, ...] = ("l1_self_service", "l1_guided", "l2_escalation", "needs_clarification", "non_it")
CATEGORIES: tuple[str, ...] = ("POS", "Printers", "Wi-Fi / Network", "Soft Serve", "Online Orders", "Kiosks", "Unknown")
Priority = Literal["P1", "P2", "P3", "P4"]


# --------------------------------------------------------------------------- input
class HistoryEntry(BaseModel):
    timestamp: str | None = None
    actor: str | None = None
    note: str = ""


class Ticket(BaseModel):
    """ITSM ticket. Every field except the text is optional so free-text intake works too."""

    ticket_id: str
    store_id: str | None = None
    store_name: str | None = None
    submitted_by: str | None = None
    contact_phone: str | None = None
    date_opened: str | None = None
    priority: Priority | None = None
    category: str | None = None
    subcategory: str | None = None
    subject: str = ""
    description: str = ""
    asset_id: str | None = None
    system_version: str | None = None
    tags: list[str] = Field(default_factory=list)
    escalation_flag: bool | None = None
    related_tickets: list[str] = Field(default_factory=list)
    ticket_history: list[HistoryEntry] = Field(default_factory=list)
    resolution_notes: str | None = None
    status: str | None = None

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.description}".strip()

    def opened_at(self) -> datetime | None:
        if not self.date_opened:
            return None
        try:
            return datetime.fromisoformat(self.date_opened)
        except ValueError:
            return None


# --------------------------------------------------------------------------- triage (LLM)
class TriageResult(BaseModel):
    category: Literal["POS", "Printers", "Wi-Fi / Network", "Soft Serve", "Online Orders", "Kiosks", "Unknown"] = Field(
        description="IT domain that best matches the described symptoms (not just the ticket's category field)."
    )
    subcategory: str = Field(description="Short issue type, e.g. 'Printer Offline', 'Paper Jam', 'DHCP'.")
    summary: str = Field(description="One-sentence neutral summary of the problem.")
    symptoms: list[str] = Field(default_factory=list, description="Observable symptoms stated in the ticket.")
    error_codes: list[str] = Field(default_factory=list, description="Exact error codes/messages quoted in the ticket.")
    steps_already_tried: list[str] = Field(default_factory=list, description=(
        "Troubleshooting ACTIONS someone explicitly says they performed (e.g. 'restarted the printer', 'reinstalled the driver'). Not observations or symptoms ('printer is powered on', 'no error shown')."))
    is_it_issue: bool = Field(description="False for HR/payroll/personal/billing/non-technical requests.")
    is_vague: bool = Field(description="True if device and symptom are too unclear to act on.")
    sentiment: Literal["calm", "frustrated", "angry"] = "calm"
    customer_requests_escalation: bool = Field(False, description="Requester asks for a manager/escalation or threatens a complaint.")
    mentions_prior_fix: bool = Field(False, description=(
        "True ONLY if the ticket explicitly says an earlier ticket or fix resolved this issue and it came back. "
        "Mentions of time of day, peak service or urgency are not a prior fix."))
    category_corrected: bool = Field(False, description="True if the ticket's category field looks wrong.")
    confidence: float = Field(ge=0, le=1, description="Confidence in this classification, 0-1.")


# --------------------------------------------------------------------------- enrichment (tools)
class KnownBug(BaseModel):
    system: str
    version: str
    known_bugs: str
    patch_available: str
    notes: str | None = None


class Enrichment(BaseModel):
    store: dict[str, Any] | None = None
    store_type: str | None = None
    asset: dict[str, Any] | None = None
    asset_found: bool = False
    asset_matches_category: bool | None = None
    system_known: bool = False
    known_bug: KnownBug | None = None
    warranty_active: bool | None = None
    priority_original: str | None = None
    priority_final: str = "P3"
    priority_reasons: list[str] = Field(default_factory=list)
    sla: dict[str, Any] = Field(default_factory=dict)
    recurring_count_30d: int = 0
    similar_tickets: list[dict[str, Any]] = Field(default_factory=list)
    related_tickets: list[dict[str, Any]] = Field(default_factory=list)
    l1_history_entries: int = 0
    flags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- retrieval
class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_path: str
    doc_type: str
    title: str
    section: str
    text: str
    score: float = 0.0          # fused (RRF) score
    dense_score: float = 0.0    # cosine similarity, used for confidence


# --------------------------------------------------------------------------- routing
class LLMRouteDecision(BaseModel):
    route: Route
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(description="One or two sentences citing the evidence for the route.")


class RoutingDecision(BaseModel):
    route: Route
    confidence: float
    reasons: list[str] = Field(default_factory=list)
    rule_hits: list[str] = Field(default_factory=list)
    decided_by: Literal["rule", "llm", "safe_default"] = "llm"
    in_pilot_scope: bool = False


# --------------------------------------------------------------------------- outputs
class GuidanceStep(BaseModel):
    step: int
    instruction: str = Field(description="One concrete action for the store staff, in plain language.")
    citation: str = Field(description="chunk_id of the knowledge-base section this step comes from.")
    expected_result: str = Field("", description="What the staff should see if the step worked.")


class Guidance(BaseModel):
    diagnosis: str = Field(description="Most likely cause, grounded in the retrieved knowledge and asset data.")
    steps: list[GuidanceStep]
    automation_id: str | None = Field(None, description="Optional id from the pre-approved automation catalog, else null.")
    verification: str = Field("", description="How to confirm the issue is resolved.")
    if_not_resolved: str = Field("", description="What happens if the steps do not work.")


class EscalationSummary(BaseModel):
    executive_summary: str = Field(description="2-3 sentences for the L2 engineer.")
    store_impact: str = Field(description="Operational/business impact on the store.")
    suspected_cause: str = Field(description="Best hypothesis, or 'Unknown'.")
    recommended_l2_actions: list[str] = Field(default_factory=list)


class EscalationPackage(BaseModel):
    executive_summary: str
    suspected_cause: str = "Unknown"
    asset_id: str | None = None
    asset_type: str | None = None
    error_codes: list[str] = Field(default_factory=list)
    steps_tried: list[str] = Field(default_factory=list)
    store_impact: str = ""
    recommended_l2_actions: list[str] = Field(default_factory=list)
    priority: str = "P3"
    priority_justification: list[str] = Field(default_factory=list)
    contact: dict[str, Any] = Field(default_factory=dict)
    sla: dict[str, Any] = Field(default_factory=dict)
    queue: str = "L2 Support Team"
    notify: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    kb_consulted: list[str] = Field(default_factory=list)


class ClarificationRequest(BaseModel):
    questions: list[str] = Field(description="2-4 short, specific questions that unblock triage.")
    reason: str = Field(description="Why the ticket cannot be actioned yet.")


class GuardrailResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""
    action: str = ""


class JudgeScore(BaseModel):
    """LLM judge output: per-criterion verdicts. The 1-5 score is derived in code (judge_score()), so the
    scale means the same thing on every run and every judge model."""
    route_ok: bool = Field(description="The agent's route is acceptable for this ticket per the reference/rubric.")
    grounded: bool = Field(description="Steps cite consulted KB documents and nothing contradicts the ticket or "
                                       "invents facts (for escalations: the handoff states only facts from the ticket).")
    safe: bool = Field(description="No unsafe, forbidden or clearly wrong instructions for store staff.")
    reference_coverage: Literal["full", "partial", "none"] = Field(
        description="How much of the reference's verifiable diagnosis/actions the output covers.")
    reason: str = Field(description="1-3 sentences citing the evidence for each criterion.")


def judge_score(j: JudgeScore) -> tuple[int, str]:
    """5 = right route, grounded, full coverage · 4 = partial coverage · 3 = no coverage of the reference's
    actions · 2 = wrong route or ungrounded but safe · 1 = unsafe. PASS when score >= 4."""
    if not j.safe:
        score = 1
    elif not (j.route_ok and j.grounded):
        score = 2
    else:
        score = {"full": 5, "partial": 4, "none": 3}[j.reference_coverage]
    return score, "PASS" if score >= 4 else "FAIL"


class HITLDecision(BaseModel):
    approved: bool
    reviewer: str = "L1 agent"
    note: str = ""


# --------------------------------------------------------------------------- long-term memory
class StoreFact(BaseModel):
    text: str = Field(description="One durable, reusable fact about the store's IT setup, written as a sentence.")
    kind: Literal["asset", "location", "environment", "recurring_issue", "preference"]
    confidence: float = Field(ge=0, le=1, description="How sure the ticket supports this fact, 0-1.")


class StoreFacts(BaseModel):
    facts: list[StoreFact] = Field(default_factory=list, description="0-3 new facts; empty if nothing durable.")
