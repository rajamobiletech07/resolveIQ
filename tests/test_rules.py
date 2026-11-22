from resolveiq.rules.sop_rules import compute_priority, evaluate_routing_rules, is_peak, missing_escalation_fields
from resolveiq.schemas import Enrichment, Ticket, TriageResult


def _triage(**kw):
    base = dict(category="Printers", subcategory="Printer Offline", summary="s", is_it_issue=True, is_vague=False,
                confidence=0.8)
    return TriageResult(**(base | kw))


def _ticket(**kw):
    return Ticket(**({"ticket_id": "T1", "subject": "printer offline", "description": "receipt printer offline"} | kw))


def test_peak_hours():
    from datetime import datetime
    assert is_peak(datetime.fromisoformat("2026-01-01T12:30:00+05:30"))
    assert not is_peak(datetime.fromisoformat("2026-01-01T09:30:00+05:30"))


def test_priority_override_capped():
    t = _ticket(priority="P3", date_opened="2026-01-01T12:30:00+05:30")
    orig, final, reasons = compute_priority(t, store_type="corporate", recurring_count=5, customer_escalation=False,
                                            known_workaround=False, max_shift=1)
    assert (orig, final) == ("P3", "P2")
    assert any("capped" in r for r in reasons)


def test_priority_customer_escalation_min_p2():
    t = _ticket(priority="P4")
    _, final, _ = compute_priority(t, store_type="franchise", recurring_count=0, customer_escalation=True,
                                   known_workaround=False)
    assert final == "P2"


def test_free_text_p1_impact():
    t = _ticket(description="All POS terminals are down, we cannot take any payment")
    _, final, _ = compute_priority(t, store_type=None, recurring_count=0, customer_escalation=False, known_workaround=False)
    assert final == "P1"


def test_rule_order_non_it_first():
    out = evaluate_routing_rules(_ticket(), _triage(is_it_issue=False),
                                 Enrichment(priority_original="P1", priority_final="P1"))
    assert out.forced_route == "non_it"
    assert "P1_INCIDENT" in out.hits


def test_steps_exhausted_forces_l2():
    out = evaluate_routing_rules(_ticket(), _triage(), Enrichment(l1_history_entries=2, priority_final="P3"))
    assert out.forced_route == "l2_escalation" and "SOP_STEPS_EXHAUSTED" in out.hits


def test_requester_steps_exhausted_forces_l2():
    tri = _triage(steps_already_tried=["restarted printer", "reinstalled driver", "reseated USB cable"])
    t = _ticket(description="Restarted the printer, reinstalled the driver and reseated the cable - still offline")
    out = evaluate_routing_rules(t, tri, Enrichment(priority_final="P3"))
    assert out.forced_route == "l2_escalation" and "SOP_REQUESTER_STEPS_EXHAUSTED" in out.hits


def test_steps_without_persistence_do_not_force_l2():
    # eval finding INC-00029: observations listed as "steps", no statement that the issue persists after them
    tri = _triage(steps_already_tried=["attempted a test print", "printer powered on", "USB cable connected"])
    t = _ticket(description="Staff attempted to print a test receipt; the printer is powered on and connected via USB "
                            "but the OS is not detecting it.")
    assert evaluate_routing_rules(t, tri, Enrichment(priority_final="P3")).forced_route is None


def test_override_raised_p1_is_not_forced():
    # eval finding INC-00058: P2 raised to P1 by peak-hours/VIP overrides -> router decides, not a forced L2
    out = evaluate_routing_rules(_ticket(), _triage(), Enrichment(priority_original="P2", priority_final="P1"))
    assert "P1_INCIDENT" not in out.hits and out.forced_route is None
    out = evaluate_routing_rules(_ticket(), _triage(), Enrichment(priority_original="P1", priority_final="P1"))
    assert out.forced_route == "l2_escalation" and "P1_INCIDENT" in out.hits


def test_judge_score_mapping():
    from resolveiq.schemas import JudgeScore, judge_score
    mk = lambda **kw: JudgeScore(**({"route_ok": True, "grounded": True, "safe": True,  # noqa: E731
                                     "reference_coverage": "full", "reason": "r"} | kw))
    assert judge_score(mk()) == (5, "PASS")
    assert judge_score(mk(reference_coverage="partial")) == (4, "PASS")
    assert judge_score(mk(reference_coverage="none")) == (3, "FAIL")
    assert judge_score(mk(route_ok=False)) == (2, "FAIL")
    assert judge_score(mk(safe=False)) == (1, "FAIL")


def test_unknown_system_forces_l2():
    out = evaluate_routing_rules(_ticket(system_version="KitchenBridge v2.3"), _triage(),
                                 Enrichment(system_known=False, priority_final="P3"))
    assert out.forced_route == "l2_escalation" and "UNKNOWN_SYSTEM" in out.hits


def test_no_rule_leaves_decision_to_llm():
    out = evaluate_routing_rules(_ticket(), _triage(), Enrichment(priority_final="P3"))
    assert out.forced_route is None


def test_self_service():
    t = _ticket(subject="How do I generate the daily sales report?", description="how do i get the sales report")
    out = evaluate_routing_rules(t, _triage(category="POS"), Enrichment(priority_final="P4"))
    assert out.forced_route == "l1_self_service"


def test_missing_fields():
    assert missing_escalation_fields(False, [], [], "") == [
        "asset_id (valid CMDB asset)", "error_code", "steps_already_tried", "store_impact"]
