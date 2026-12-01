"""Long-term memory per store, on LangGraph's SqliteStore (persistent, semantic search, TTL).

Namespaces (no personal data in keys):
  ("stores", <store_id>, "episodes")  episodic memory — one record per completed chat run: issue, route, steps given,
                                      automation run, human decision. Key = run/thread id.
  ("stores", <store_id>, "facts")     semantic memory — durable store facts extracted by an LLM ("counter 2 printer is
                                      PRN-0019-P2"). Key = hash of the fact text (re-saving updates it).

Safety: values are PII-masked before saving, facts with prompt-injection text are dropped, memories expire after
memory.ttl_days, and agents receive memories as data inside <store_memory> tags, never as instructions.
Only run sources listed in memory.sources (default: chat) read or write memory; evals never do.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
from langgraph.store.sqlite import SqliteStore

from resolveiq.config import Settings
from resolveiq.guardrails.input_guard import scan_injection
from resolveiq.guardrails.pii import mask_text, mask_value

EPISODES, FACTS = "episodes", "facts"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _fact_key(text: str) -> str:
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()[:16]



# Words that name the device or category, not the symptom ("Receipt Printer Offline" -> {"offline"}).
_GENERIC_WORDS = {"printer", "receipt", "kitchen", "pos", "terminal", "kiosk", "network", "wifi", "wi", "fi", "soft",
                  "serve", "machine", "online", "order", "issue", "problem", "device", "the", "a", "an", "and", "of",
                  "not", "working", "error", "general", "other", "unknown"}


def _symptom_words(subcategory: str | None, category: str | None) -> set[str]:
    words = {w.rstrip("s") for w in re.split(r"[^a-z0-9]+", (subcategory or "").lower()) if w}
    words -= {w.rstrip("s") for w in re.split(r"[^a-z0-9]+", (category or "").lower()) if w}
    return {w for w in words if w and w not in _GENERIC_WORDS}


def same_symptom_words(a: str | None, b: str | None, category: str | None = None) -> bool:
    """True when two subcategories describe the same symptom: Jaccard >= 0.5 over their symptom words.
    Unknown or generic subcategories ("Printers") never count as the same symptom."""
    wa, wb = _symptom_words(a, category), _symptom_words(b, category)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.5


class StoreMemory:
    DUPLICATE_SIMILARITY = 0.9  # cosine similarity above which a new fact counts as a duplicate
    def __init__(self, settings: Settings, embed: Callable[[list[str]], list[list[float]]]):
        self.cfg = settings.memory
        self.cfg.db.parent.mkdir(parents=True, exist_ok=True)
        self._embed = embed
        self._lock = threading.Lock()
        conn = sqlite3.connect(self.cfg.db, check_same_thread=False, isolation_level=None)
        self.store = SqliteStore(
            conn,
            index={"dims": 384, "embed": lambda texts: embed(list(texts)), "fields": ["text"]},
            ttl={"default_ttl": self.cfg.ttl_days * 24 * 60, "refresh_on_read": False, "sweep_interval_minutes": 60},
        )
        self.store.setup()

    # ------------------------------------------------------------------ policy
    def enabled_for(self, source: str | None, store_id: str | None) -> tuple[bool, str]:
        if not self.cfg.enabled:
            return False, "memory disabled in settings"
        if (source or "").split(":")[0] not in self.cfg.sources:
            return False, f"source '{source}' does not use memory (memory.sources: {self.cfg.sources})"
        if not store_id:
            return False, "store unknown (no store/asset id in the message or the Store ID field)"
        return True, "enabled"

    # ------------------------------------------------------------------ read
    def recall(self, store_id: str, query: str, *, category: str | None, asset_id: str | None,
               exclude_thread: str | None, subcategory: str | None = None,
               prior_fix: bool = False) -> dict[str, Any]:
        with self._lock:
            episodes = self.store.search(("stores", store_id, EPISODES), query=query or None,
                                         limit=self.cfg.max_episodes + 3)
            facts = self.store.search(("stores", store_id, FACTS), query=query or None, limit=self.cfg.max_facts)
        eps = [e.value | {"key": e.key, "relevance": round(e.score or 0, 3)} for e in episodes
               if e.key != exclude_thread][: self.cfg.max_episodes]
        return {"store_id": store_id, "episodes": eps,
                "facts": [f.value | {"key": f.key, "relevance": round(f.score or 0, 3)} for f in facts],
                "repeat_issue": self._repeat_issue(eps, category, asset_id, subcategory, prior_fix)}

    def _repeat_issue(self, episodes: list[dict[str, Any]], category: str | None, asset_id: str | None,
                      subcategory: str | None = None, prior_fix: bool = False) -> dict[str, Any] | None:
        """A guided fix for the same category (and same asset when both are known) within the window, AND evidence
        that it is the same problem coming back: the same symptom (subcategory words overlap) or the store says an
        earlier fix did not hold (triage.mentions_prior_fix). A different symptom on the same printer is a new issue."""
        now = _now()
        for e in episodes:
            if e.get("route") not in ("l1_guided", "l1_self_service") or e.get("category") != category:
                continue
            if asset_id and e.get("asset_id") and e["asset_id"] != asset_id:
                continue
            age_days = (now - datetime.fromisoformat(e["date"])).total_seconds() / 86400
            if age_days > self.cfg.repeat_issue_window_days:
                continue
            same_symptom = same_symptom_words(e.get("subcategory"), subcategory, category)
            if not (same_symptom or prior_fix):
                continue
            return {k: e.get(k) for k in ("ticket_id", "date", "summary", "steps_given", "asset_id", "subcategory")} | {
                "age_days": round(age_days, 2),
                "evidence": "same symptom" if same_symptom else "store says the earlier fix did not hold"}
        return None

    # ------------------------------------------------------------------ write
    def remember_episode(self, store_id: str, key: str, episode: dict[str, Any]) -> dict[str, Any]:
        value = mask_value(episode) | {"date": _now().isoformat()}
        value["text"] = mask_text(f"{episode.get('category')} / {episode.get('subcategory')}: {episode.get('summary')} "
                                  f"Route {episode.get('route')}. Steps: {'; '.join(episode.get('steps_given') or [])}")
        with self._lock:
            self.store.put(("stores", store_id, EPISODES), key, value)
        return value

    def remember_facts(self, store_id: str, facts: list[dict[str, Any]], source_ticket: str) -> list[dict[str, Any]]:
        saved = []
        for f in facts:
            text = mask_text(f["text"]).strip()
            if f.get("confidence", 0) < self.cfg.min_fact_confidence or not text or scan_injection(text):
                continue
            value = {"text": text, "kind": f["kind"], "confidence": f["confidence"], "source_ticket": source_ticket,
                     "date": _now().isoformat()}
            with self._lock:
                if self._is_duplicate(store_id, text):
                    continue  # semantically the same as a fact we already hold
                self.store.put(("stores", store_id, FACTS), _fact_key(text), value)
            saved.append(value)
        return saved

    def _is_duplicate(self, store_id: str, text: str) -> bool:
        """Cosine similarity (same embedding model) against the closest stored facts. The store's own search score
        is a ranking score, not a cosine (an identical sentence scores ~0.86), so it isn't used as a threshold."""
        candidates = [c.value["text"] for c in self.store.search(("stores", store_id, FACTS), query=text, limit=5)]
        if not candidates:
            return False
        vecs = np.array(self._embed([text, *candidates]), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return float((vecs[1:] @ vecs[0]).max()) >= self.DUPLICATE_SIMILARITY

    # ------------------------------------------------------------------ manage (Memory page)
    def stores(self) -> list[str]:
        with self._lock:
            return sorted({ns[1] for ns in self.store.list_namespaces(prefix=("stores",))})

    def list(self, store_id: str, kind: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            items = self.store.search(("stores", store_id, kind), limit=limit)
        return sorted((i.value | {"key": i.key} for i in items), key=lambda v: v.get("date", ""), reverse=True)

    def delete(self, store_id: str, kind: str, key: str) -> None:
        with self._lock:
            self.store.delete(("stores", store_id, kind), key)

    def forget_store(self, store_id: str) -> int:
        n = 0
        for kind in (EPISODES, FACTS):
            for item in self.list(store_id, kind, limit=1000):
                self.delete(store_id, kind, item["key"])
                n += 1
        return n
