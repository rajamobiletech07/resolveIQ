"""Retrieval (RAG) building block of the simulated platform: hybrid dense + BM25 search in Qdrant.

* Chunking: markdown split by H2 section (H3 when a section is long), so every chunk is a
  self-contained runbook step block with a stable, citable id: "runbooks/printer-offline.md#immediate-steps".
* Payload metadata: doc_type, categories, systems -> filters cut cross-category noise.
* Hybrid: dense (bge-small) catches paraphrases, sparse BM25 catches exact tokens
  (E04, TM-T88VI, v4.2.1); Qdrant fuses both with Reciprocal Rank Fusion.
* Embeddings are cached in runtime/kb_cache.npz. In `embedded` mode an in-memory Qdrant is
  loaded from that cache at startup (no Docker, no file locks between UI and CLI).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np

from resolveiq.config import Settings
from resolveiq.schemas import RetrievedChunk

DOC_TYPES = {"runbooks": "runbook", "faq": "faq", "sop": "sop", "system-specs": "spec"}
PREFIX_CATEGORY = [
    ("pos-printer", ["POS", "Printers"]), ("printer", ["Printers"]), ("pos", ["POS"]),
    ("network", ["Wi-Fi / Network"]), ("kiosk", ["Kiosks"]), ("soft-serve", ["Soft Serve"]),
    ("online-orders", ["Online Orders"]),
    ("foodtech", ["POS"]), ("orbitpos", ["POS"]), ("epson", ["Printers", "POS"]), ("star", ["Printers", "POS"]),
    ("netlink", ["Wi-Fi / Network"]), ("creamtech", ["Soft Serve"]), ("frostypro", ["Soft Serve"]),
    ("printers", ["Printers"]), ("kiosks", ["Kiosks"]),
]
GENERAL = "General"


@dataclass
class Chunk:
    chunk_id: str
    doc_path: str
    doc_type: str
    title: str
    section: str
    categories: list[str]
    systems: list[str]
    text: str


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "section"


def doc_categories(doc_path: str) -> list[str]:
    name = Path(doc_path).stem
    if doc_path.startswith("sop/"):
        return [GENERAL]
    for prefix, cats in PREFIX_CATEGORY:
        if name.startswith(prefix):
            return cats
    return [GENERAL]


def chunk_markdown(doc_path: str, text: str, systems_vocab: set[str], max_chars: int) -> list[Chunk]:
    lines = text.splitlines()
    title = next((l.lstrip("# ").strip() for l in lines if l.startswith("# ")), Path(doc_path).stem)
    doc_type = DOC_TYPES.get(doc_path.split("/")[0], "doc")
    cats = doc_categories(doc_path)
    sections: list[tuple[str, list[str]]] = []
    current, buf = "Overview", []
    for line in lines:
        if line.startswith("## "):
            if buf:
                sections.append((current, buf))
            current, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if buf:
        sections.append((current, buf))

    pieces: list[tuple[str, str]] = []
    for name, body in sections:
        body_text = "\n".join(body).strip()
        if not body_text or set(body_text) <= set("-\n "):
            continue
        if len(body_text) <= max_chars:
            pieces.append((name, body_text))
            continue
        sub, sub_buf = name, []          # split long sections at H3
        for line in body:
            if line.startswith("### ") and sub_buf:
                pieces.append((sub, "\n".join(sub_buf).strip()))
                sub, sub_buf = f"{name} › {line[4:].strip()}", []
            else:
                sub_buf.append(line)
        if sub_buf:
            pieces.append((sub, "\n".join(sub_buf).strip()))

    chunks, seen = [], set()
    for name, body in pieces:
        body = body[: max_chars * 2]
        cid = f"{doc_path}#{_slug(name)}"
        n = 2
        while cid in seen:
            cid, n = f"{doc_path}#{_slug(name)}-{n}", n + 1
        seen.add(cid)
        low = body.lower()
        systems = sorted(s for s in systems_vocab if s.lower() in low or s.lower() in title.lower())
        chunks.append(Chunk(cid, doc_path, doc_type, title, name, cats, systems, f"{title} — {name}\n{body}"))
    return chunks


class KBIndex:
    _lock = threading.Lock()

    def __init__(self, settings: Settings, systems_vocab: set[str] | None = None):
        self.settings = settings
        self.cfg = settings.retrieval
        self.kb_dir = settings.dataset_dir / "kb"
        self.cache_path = settings.runtime_dir / "kb_cache.npz"
        self.meta_path = settings.runtime_dir / "kb_chunks.json"
        self.systems_vocab = systems_vocab or set()
        self._dense = None
        self._sparse = None
        self._client = None
        self.chunks: list[Chunk] = []

    # ------------------------------------------------------------------ models
    def _models(self) -> tuple[Any, Any]:
        if self._dense is None:
            from fastembed import SparseTextEmbedding, TextEmbedding

            self._dense = TextEmbedding(self.cfg.dense_model)
            self._sparse = SparseTextEmbedding(self.cfg.sparse_model)
        return self._dense, self._sparse

    # ------------------------------------------------------------------ build
    def kb_fingerprint(self) -> str:
        h = hashlib.sha256()
        for p in sorted(self.kb_dir.rglob("*.md")):
            h.update(p.relative_to(self.kb_dir).as_posix().encode())
            h.update(p.read_bytes())
        h.update(f"{self.cfg.dense_model}|{self.cfg.sparse_model}|{self.cfg.max_chunk_chars}".encode())
        return h.hexdigest()[:16]

    def load_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        for p in sorted(self.kb_dir.rglob("*.md")):
            rel = p.relative_to(self.kb_dir).as_posix()
            chunks.extend(chunk_markdown(rel, p.read_text(), self.systems_vocab, self.cfg.max_chunk_chars))
        return chunks

    def build(self, force: bool = False) -> dict[str, Any]:
        """Chunk + embed the KB and write the cache. Skips work when the KB is unchanged."""
        fp = self.kb_fingerprint()
        if not force and self.cache_path.exists() and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text())
            if meta.get("fingerprint") == fp:
                return {"status": "up_to_date", "chunks": len(meta["chunks"]), "fingerprint": fp}
        chunks = self.load_chunks()
        dense_model, sparse_model = self._models()
        texts = [c.text for c in chunks]
        dense = np.array([v for v in dense_model.embed(texts, batch_size=32)], dtype=np.float32)
        sparse = list(sparse_model.embed(texts, batch_size=32))
        np.savez_compressed(
            self.cache_path, dense=dense,
            sparse_idx=np.array([s.indices for s in sparse], dtype=object),
            sparse_val=np.array([s.values for s in sparse], dtype=object),
        )
        self.meta_path.write_text(json.dumps({"fingerprint": fp, "chunks": [asdict(c) for c in chunks]}))
        self._client = None
        docs = len({c.doc_path for c in chunks})
        return {"status": "built", "chunks": len(chunks), "documents": docs, "fingerprint": fp}

    def ingest(self, force: bool = False) -> dict[str, Any]:
        """Build the embedding cache if needed, then (re)load the vector store — the Qdrant server in server mode."""
        result = self.build(force=force)
        self._client = None
        if force and self.cfg.qdrant_mode == "server":  # make sure the server copy is replaced too
            meta = json.loads(self.meta_path.read_text())
            self.chunks = [Chunk(**c) for c in meta["chunks"]]
            self._push(self._connect(), np.load(self.cache_path, allow_pickle=True), meta["fingerprint"])
        self._ensure_loaded()
        result.update({"vector_store": self.cfg.qdrant_mode,
                       "qdrant_url": self.cfg.qdrant_url if self.cfg.qdrant_mode == "server" else None,
                       "collection": self.cfg.collection})
        return result

    def is_built(self) -> bool:
        return self.cache_path.exists() and self.meta_path.exists()

    # ------------------------------------------------------------------ qdrant
    def _connect(self) -> Any:
        from qdrant_client import QdrantClient

        if self.cfg.qdrant_mode != "server":
            return QdrantClient(location=":memory:")
        client = QdrantClient(url=self.cfg.qdrant_url, timeout=30)
        try:
            client.get_collections()
        except Exception as exc:  # noqa: BLE001 - turn a connection error into an actionable message
            raise RuntimeError(
                f"Qdrant server not reachable at {self.cfg.qdrant_url}. Start it with "
                "`docker compose -f infra/qdrant/docker-compose.yml up -d`, or set retrieval.qdrant_mode: embedded."
            ) from exc
        return client

    def _collection_current(self, client: Any, fingerprint: str, n_chunks: int) -> bool:
        name = self.cfg.collection
        if not client.collection_exists(name):
            return False
        if (client.count(name, exact=True).count or 0) != n_chunks:
            return False
        points, _ = client.scroll(name, limit=1, with_payload=["fingerprint"])
        return bool(points) and (points[0].payload or {}).get("fingerprint") == fingerprint

    def _push(self, client: Any, cache: Any, fingerprint: str) -> None:
        """(Re)create the collection and upload every chunk with its dense + BM25 vectors."""
        from qdrant_client import models

        name = self.cfg.collection
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(size=cache["dense"].shape[1], distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if self.cfg.qdrant_mode == "server":  # payload indexes speed up the category / doc filters on a real server
            client.create_payload_index(name, "categories", models.PayloadSchemaType.KEYWORD)
            client.create_payload_index(name, "doc_type", models.PayloadSchemaType.KEYWORD)
        points = [
            models.PointStruct(
                id=i,
                vector={"dense": cache["dense"][i].tolist(),
                        "bm25": models.SparseVector(indices=[int(x) for x in cache["sparse_idx"][i]],
                                                    values=[float(x) for x in cache["sparse_val"][i]])},
                payload={**asdict(c), "fingerprint": fingerprint},
            )
            for i, c in enumerate(self.chunks)
        ]
        for start in range(0, len(points), 256):
            client.upsert(name, points[start:start + 256], wait=True)

    def _ensure_loaded(self) -> Any:
        """Connect to the vector store. Server mode reuses the collection when it matches the KB fingerprint
        (written by `main.py ingest`); embedded mode loads the cached vectors into memory on every start."""
        with self._lock:
            if self._client is not None:
                return self._client
            if not self.is_built() or json.loads(self.meta_path.read_text()).get("fingerprint") != self.kb_fingerprint():
                self.build()
            meta = json.loads(self.meta_path.read_text())
            self.chunks = [Chunk(**c) for c in meta["chunks"]]
            cache = np.load(self.cache_path, allow_pickle=True)
            client = self._connect()
            if not self._collection_current(client, meta["fingerprint"], len(self.chunks)):
                self._push(client, cache, meta["fingerprint"])
            self._client = client
            self._dense_matrix = cache["dense"]
            return client

    def search(self, query: str, categories: list[str] | None = None, k: int | None = None) -> list[RetrievedChunk]:
        from qdrant_client import models

        client = self._ensure_loaded()
        dense_model, sparse_model = self._models()
        k = k or self.cfg.top_k
        qd = next(iter(dense_model.query_embed(query)))
        qs = next(iter(sparse_model.query_embed(query)))
        flt = None
        if categories:
            flt = models.Filter(must=[models.FieldCondition(
                key="categories", match=models.MatchAny(any=list(dict.fromkeys([*categories, GENERAL]))))])
        prefetch = [
            models.Prefetch(query=qd.tolist(), using="dense", limit=self.cfg.prefetch_k, filter=flt),
            models.Prefetch(query=models.SparseVector(indices=qs.indices.tolist(), values=qs.values.tolist()),
                            using="bm25", limit=self.cfg.prefetch_k, filter=flt),
        ]
        res = client.query_points(self.cfg.collection, prefetch=prefetch,
                                  query=models.FusionQuery(fusion=models.Fusion.RRF), limit=k, with_payload=True)
        qn = qd / (np.linalg.norm(qd) or 1.0)
        out = []
        for p in res.points:
            vec = self._dense_matrix[int(p.id)]
            cos = float(np.dot(qn, vec / (np.linalg.norm(vec) or 1.0)))
            pl = p.payload or {}
            out.append(RetrievedChunk(chunk_id=pl["chunk_id"], doc_path=pl["doc_path"], doc_type=pl["doc_type"],
                                      title=pl["title"], section=pl["section"], text=pl["text"],
                                      score=float(p.score), dense_score=round(cos, 4)))
        return out

    def stats(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {"built": False}
        meta = json.loads(self.meta_path.read_text())
        chunks = meta["chunks"]
        by_type: dict[str, int] = {}
        for c in chunks:
            by_type[c["doc_type"]] = by_type.get(c["doc_type"], 0) + 1
        return {"built": True, "chunks": len(chunks), "documents": len({c["doc_path"] for c in chunks}),
                "by_type": by_type, "fingerprint": meta["fingerprint"], "mode": self.cfg.qdrant_mode,
                "collection": self.cfg.collection,
                "qdrant_url": self.cfg.qdrant_url if self.cfg.qdrant_mode == "server" else None,
                "up_to_date": meta["fingerprint"] == self.kb_fingerprint()}
