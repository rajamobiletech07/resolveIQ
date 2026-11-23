"""Node 2 (Enrichment: structured-data tools) and Node 3 (Retrieval: hybrid RAG).
No LLM here: facts come from tools so they are exact and auditable."""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable

from resolveiq.agents.state import AgentState
from resolveiq.observability.tracing import traced_call
from resolveiq.platform_sim.data_service import EXPECTED_ASSET_TYPES
from resolveiq.rules.sop_rules import compute_priority, sla_deadlines
from resolveiq.schemas import Enrichment, Ticket, TriageResult
from resolveiq.services import Services

ASSET_ID_RE = re.compile(r"\b[A-Z]{2,4}-\d{4}-[A-Z]?\d{1,2}\b")   # e.g. PRN-0019-P2, POS-0412-T2, RTR-0001-01
STORE_ID_RE = re.compile(r"\bSW-\d{4}\b")


def _asset_from_memory(svc: Services, memory: dict[str, Any] | None, category: str) -> str | None:
    expected = EXPECTED_ASSET_TYPES.get(category)
    for fact in (memory or {}).get("facts", []):
        for aid in ASSET_ID_RE.findall(fact.get("text", "")):
            asset = svc.data.get_asset(aid)
            if asset and asset.get("store_id") == (memory or {}).get("store_id") and (
                    not expected or asset["asset_type"] in expected):
                return aid
    return None


def make_enrich(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def enrich(state: AgentState) -> dict[str, Any]:
        ticket = Ticket.model_validate(state["ticket"])
        tri = TriageResult.model_validate({k: v for k, v in state["triage"].items() if k != "source"})
        flags: list[str] = []
        with svc.audit.node(state["run_id"], "enrich", ticket.ticket_id) as log:
            # asset: from the field, or detected in free text (chat intake)
            asset_id = ticket.asset_id
            if not asset_id and (m := ASSET_ID_RE.search(ticket.text)):
                asset_id = m.group(0)
                flags.append("asset_detected_in_text")
            if not asset_id:  # semantic memory: a remembered store fact names the device ("counter 2 printer is …")
                asset_id = _asset_from_memory(svc, state.get("memory"), tri.category)
                if asset_id:
                    flags.append("asset_from_memory")
            asset = traced_call("lookup-asset", "tool", {"asset_id": asset_id}, lambda: svc.data.get_asset(asset_id),
                                lambda a: {"found": bool(a), **{k: (a or {}).get(k) for k in (
                                    "asset_type", "make", "system_version", "warranty_expiry")}})
            store_id = ticket.store_id or (asset or {}).get("store_id")
            if not store_id and (m := STORE_ID_RE.search(ticket.text)):
                store_id = m.group(0)
                flags.append("store_detected_in_text")
            store = traced_call("lookup-store", "tool", {"store_id": store_id}, lambda: svc.data.get_store(store_id),
                                lambda s: {"found": bool(s), **{k: (s or {}).get(k) for k in (
                                    "store_name", "city", "store_type")}})
            if asset_id and not asset:
                flags.append("asset_not_in_cmdb")
            expected = EXPECTED_ASSET_TYPES.get(tri.category)
            matches = None
            if asset and expected:
                matches = asset["asset_type"] in expected
                if not matches:
                    flags.append("asset_category_mismatch")
            system_version = ticket.system_version or (asset or {}).get("system_version")
            system_known, bug = traced_call(
                "lookup-known-bugs", "tool", {"system_version": system_version},
                lambda: svc.data.known_bug(system_version),
                lambda r: {"system_known": r[0], "version_matrix_row": r[1].model_dump() if r[1] else None})
            if system_version and not system_known:
                flags.append("unknown_system")
            warranty = None
            if asset and asset.get("warranty_expiry"):
                opened = ticket.opened_at()
                ref = opened.date() if opened else date.today()
                warranty = date.fromisoformat(asset["warranty_expiry"]) >= ref
            lookup = ticket.model_copy(update={"store_id": store_id, "category": ticket.category or tri.category})
            recurring = svc.data.recurring_count(lookup)
            known_workaround = bool(bug and bug.patch_available.lower().startswith(("yes", "partial")))
            original, final, reasons = traced_call(
                "compute-priority", "tool",
                {"reported_priority": ticket.priority, "date_opened": ticket.date_opened,
                 "store_type": (store or {}).get("store_type"), "recurring_count_30d": recurring,
                 "customer_escalation": tri.customer_requests_escalation, "known_workaround": known_workaround},
                lambda: compute_priority(ticket, store_type=(store or {}).get("store_type"), recurring_count=recurring,
                                         customer_escalation=tri.customer_requests_escalation,
                                         known_workaround=known_workaround, max_shift=svc.settings.priority.max_shift),
                lambda r: {"priority": f"{r[0]}->{r[1]}", "reasons": r[2]})
            sla_cat = tri.category if tri.category != "Unknown" else ticket.category
            sla = traced_call("lookup-sla", "tool", {"priority": final, "category": sla_cat},
                              lambda: svc.data.sla(final, sla_cat))
            similar = traced_call("find-similar-tickets", "retriever", {"query": ticket.subject, "category": tri.category},
                                  lambda: svc.data.similar_resolved(ticket, tri.category),
                                  lambda r: [{"ticket_id": x["ticket_id"], "similarity": x["similarity"]} for x in r])
            if tri.category_corrected:
                flags.append("category_corrected")
            if state.get("injection_detected"):
                flags.append("prompt_injection")
            enr = Enrichment(
                store=store, store_type=(store or {}).get("store_type"), asset=asset, asset_found=bool(asset),
                asset_matches_category=matches, system_known=system_known, known_bug=bug, warranty_active=warranty,
                priority_original=original, priority_final=final, priority_reasons=reasons,
                sla=sla | sla_deadlines(sla, ticket.opened_at()), recurring_count_30d=recurring,
                similar_tickets=similar,
                related_tickets=svc.data.related(ticket.related_tickets),
                l1_history_entries=len(ticket.ticket_history), flags=flags,
            )
            log.update({"asset_found": enr.asset_found, "priority": f"{original}->{final}", "flags": flags})
        bug_txt = (f" · known bug: {bug.known_bugs} ({bug.patch_available})"
                   if bug and bug.known_bugs.lower() != "none known" else "")
        return {
            "enrichment": enr.model_dump() | {"asset_id_used": asset_id, "system_version_used": system_version},
            "trace": [{"node": "Enrichment (tools)",
                       "summary": f"store {store_id or '—'} ({enr.store_type or 'unknown'}) · asset "
                                  f"{asset_id or '—'} {'✓ in CMDB' if asset else '✗ not found' if asset_id else ''}"
                                  f" · priority {original}→{final} · {recurring} similar tickets at store in 30d"
                                  f"{bug_txt}" + (f" · flags: {', '.join(flags)}" if flags else ""),
                       "data": {"priority_reasons": reasons, "sla": enr.sla,
                                "similar_tickets": enr.similar_tickets}}],
        }
    return enrich


def retrieval_request(state: AgentState) -> tuple[str, list[str] | None]:
    """Query text + category filter for the KB search (shared by the node and its trace input)."""
    ticket, tri, enr = state["ticket"], state["triage"], state["enrichment"]
    parts = [ticket.get("subject") or "", tri.get("summary") or "", " ".join(tri.get("symptoms", [])[:3]),
             " ".join(tri.get("error_codes", [])), enr.get("system_version_used") or ""]
    query = " ".join(p for p in parts if p).strip()[:1000]
    categories = [tri["category"]] if tri.get("category") not in (None, "Unknown") else None
    return query, categories


def make_retrieve(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def retrieve(state: AgentState) -> dict[str, Any]:
        ticket = state["ticket"]
        query, categories = retrieval_request(state)
        with svc.audit.node(state["run_id"], "retrieve", ticket["ticket_id"]) as log:
            chunks = svc.kb.search(query, categories=categories)
            log.update({"query": query[:200], "filter": categories,
                        "hits": [(c.chunk_id, round(c.dense_score, 3)) for c in chunks]})
        docs = list(dict.fromkeys(c.doc_path for c in chunks))
        top = chunks[0].dense_score if chunks else 0.0
        return {
            "retrieval_query": query,
            "retrieved": [c.model_dump() for c in chunks],
            "trace": [{"node": "Retrieval (hybrid RAG)",
                       "summary": f"{len(chunks)} chunks from {len(docs)} docs · filter {categories or 'none'} · "
                                  f"top match {chunks[0].chunk_id if chunks else '—'} (cos {top:.2f})",
                       "data": [{"chunk_id": c.chunk_id, "rrf": round(c.score, 3), "cosine": c.dense_score}
                                for c in chunks]}],
        }
    return retrieve
