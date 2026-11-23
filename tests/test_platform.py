import pytest

from resolveiq.platform_sim.kb_index import chunk_markdown, doc_categories
from resolveiq.schemas import Ticket


def test_tickets_and_labels_loaded(data):
    assert len(data.tickets) >= 256
    assert len(data.labels()) == 220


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


def test_duckdb_file_is_built_once_and_opened_read_only(settings, tmp_path):
    from resolveiq.platform_sim.data_service import DataService

    db = tmp_path / "platform.duckdb"
    d = DataService(settings.dataset_dir, db)
    tables = {r["table_name"] for r in d.query("select table_name from duckdb_tables()")}
    assert {"stores", "assets", "sla", "version_matrix", "tickets", "labels", "train_index", "_meta"} <= tables
    assert d.is_current()
    assert {r["category"] for r in d.query("select distinct category from tickets")} >= {
        "POS", "Printers", "Wi-Fi / Network", "Soft Serve", "Online Orders", "Kiosks"}
    assert "contact_phone" not in {r["column_name"] for r in d.query(
        "select column_name from duckdb_columns() where table_name = 'tickets'")}   # no contact data in the table
    with pytest.raises(Exception):
        d.con.execute("create table x (a int)")                                     # app connection is read-only
    d2 = DataService(settings.dataset_dir, db)                                      # second open reuses the file
    assert d2.get_store("SW-0003")["store_id"] == "SW-0003"


def test_every_category_has_an_automation(engine):
    for cat in ("POS", "Printers", "Wi-Fi / Network", "Soft Serve", "Online Orders", "Kiosks"):
        assert engine.svc.catalog.for_category(cat), cat
