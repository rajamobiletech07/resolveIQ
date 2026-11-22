import pytest

from resolveiq.platform_sim.kb_index import chunk_markdown, doc_categories
from resolveiq.schemas import Ticket


def test_tickets_and_labels_loaded(data):
    assert len(data.tickets) >= 256
    assert len(data.labels()) == 220


def test_index_paths_resolve(data):
    row = data.train_index()[0]
    assert data.resolve_index_path(row["filename"]) is not None   # 'raw/...' resolved to tickets/train/


def test_known_bug_lookup(data):
    known, bug = data.known_bug("FoodTech POS v4.2.1")
    assert known and "flicker" in bug.known_bugs.lower()
    known, bug = data.known_bug("KitchenBridge v2.3")
    assert not known and bug is None


def test_sla_lookup(data):
    assert data.sla("P1", "Printers")["first_response_minutes"] == 15


def test_similar_excludes_self(data):
    t = Ticket.model_validate(data.get_ticket("INC-00162"))
    assert all(s["ticket_id"] != "INC-00162" for s in data.similar_resolved(t, "POS"))


def test_doc_categories():
    assert doc_categories("runbooks/pos-printer-integration.md") == ["POS", "Printers"]
    assert doc_categories("sop/escalation-procedure.md") == ["General"]


def test_chunking_ids_unique():
    md = "# T\n\n## Steps\n1. Do a thing with the printer\n\n## Steps\n2. Another\n"
    chunks = chunk_markdown("runbooks/x.md", md, set(), 2400)
    assert len({c.chunk_id for c in chunks}) == len(chunks) == 2


@pytest.mark.slow
def test_hybrid_retrieval_finds_printer_runbook(engine):
    hits = engine.svc.kb.search("receipt printer offline not detected on POS", categories=["Printers"])
    assert any(h.doc_path.startswith("runbooks/printer") for h in hits[:3])
    assert all("Printers" in h.text or h.doc_type in ("sop", "faq", "spec", "runbook") for h in hits)
