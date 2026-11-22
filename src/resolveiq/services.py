"""Service container: the simulated phData Intelligence Platform building blocks, wired once."""
from __future__ import annotations

from dataclasses import dataclass

from resolveiq.config import PROJECT_ROOT, Settings, get_settings
from resolveiq.llm.provider import LLMGateway
from resolveiq.observability.audit import AuditLog
from resolveiq.platform_sim.data_service import DataService
from resolveiq.platform_sim.itsm_mock import ITSM, AutomationCatalog
from resolveiq.platform_sim.kb_index import KBIndex


@dataclass
class Services:
    settings: Settings
    data: DataService        # structured IT data (stores, assets, SLA, version matrix, ticket history)
    kb: KBIndex              # retrieval over runbooks / FAQ / SOP / specs
    itsm: ITSM               # tool endpoints: update ticket, comment, notify, approvals, automations
    catalog: AutomationCatalog
    llm: LLMGateway
    audit: AuditLog


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or get_settings()
    audit = AuditLog(settings.observability.audit_db)
    data = DataService(settings.dataset_dir)
    return Services(
        settings=settings,
        data=data,
        kb=KBIndex(settings, systems_vocab=data.known_systems()),
        itsm=ITSM(settings.observability.itsm_db),
        catalog=AutomationCatalog(PROJECT_ROOT / "config" / "automations.yaml"),
        llm=LLMGateway(settings, audit),
        audit=audit,
    )
