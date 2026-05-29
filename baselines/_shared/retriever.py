"""Lazy, cached KB retriever shared by the vanilla_rag / etr / dtr baselines.

The first time a knowledge base is needed, its dense index is built (embedding
every entry once) and cached to ``baselines/_shared/.index_cache/``. Subsequent
runs load the cached index instantly. The embedder also caches per-text
embeddings, so query embedding of repeated inputs is free.
"""

from __future__ import annotations

from pathlib import Path

from baselines._shared.embedder import Embedder
from baselines._shared.kb import build_kb_index
from baselines._shared.vector_index import VectorIndex, SearchHit

_CACHE_DIR = Path(__file__).resolve().parent / ".index_cache"

# Which KB each task retrieves against (== ground_truth.target_type).
TASK_TARGET_KB = {
    "rcm": "cwe", "wim": "cve", "atd": "mitre", "esd": "capec",
    "ata": "mitre", "vca": "cwe",
}


class KBRetriever:
    """Holds one shared Embedder + lazily-built per-KB vector indexes."""

    def __init__(self, *, cache_dir: Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else _CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = Embedder(cache_dir=self.cache_dir / "emb")
        self._indexes: dict[str, VectorIndex] = {}

    def index_for(self, kind: str) -> VectorIndex:
        if kind in self._indexes:
            return self._indexes[kind]
        cached = self.cache_dir / f"kb_{kind}.npz"
        if cached.exists():
            idx = VectorIndex.load(self.cache_dir / f"kb_{kind}")
        else:
            idx = build_kb_index(kind, self.embedder, out_dir=self.cache_dir,
                                 show_progress=True)
        self._indexes[kind] = idx
        return idx

    def retrieve(self, query: str, kind: str, k: int = 5) -> list[SearchHit]:
        idx = self.index_for(kind)
        qv = self.embedder.embed_one(query)
        return idx.search(qv, k=k)

    def retrieve_for_task(self, query: str, task: str, k: int = 5) -> list[SearchHit]:
        return self.retrieve(query, TASK_TARGET_KB[task], k=k)


def format_candidates(hits: list[SearchHit], *, max_chars: int = 600) -> str:
    """Render retrieved KB entries into a compact context block for the prompt."""
    lines = []
    for h in hits:
        body = h.text[:max_chars]
        lines.append(f"[{h.doc_id}] {h.title}\n{body}")
    return "\n\n".join(lines)
