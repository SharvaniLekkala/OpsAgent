"""Hybrid RAG retriever for equipment troubleshooting runbooks.

Combines sentence-transformers embeddings in ChromaDB with BM25 lexical ranking
via Reciprocal Rank Fusion (RRF), returning stable section IDs for citation.

Heavy ML imports (`sentence_transformers`) are loaded lazily so importing this
module, FastAPI, or pytest collection stays fast.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import chromadb
from rank_bm25 import BM25Okapi

from opsagent.metrics import METRICS

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_RUNBOOKS_DIR = Path(__file__).resolve().parents[2] / "data" / "runbooks"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

_EMBEDDER_CACHE: dict[str, Any] = {}
_INDEX_CACHE: dict[str, HybridRunbookIndex] = {}


@dataclass
class RunbookSection:
    """Parsed runbook section or chunk with stable section_id."""

    section_id: str
    asset_type: str
    title: str
    content: str
    parent_section_id: str | None = None


def _get_embedder(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    if model_name not in _EMBEDDER_CACHE:
        from sentence_transformers import SentenceTransformer as _ST

        _EMBEDDER_CACHE[model_name] = _ST(model_name)
    return _EMBEDDER_CACHE[model_name]


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping character windows aligned on word boundaries."""
    if chunk_size <= 0 or len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - max(0, min(chunk_overlap, chunk_size - 1)))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            ws = text.rfind(" ", start + step // 2, end)
            if ws > start:
                end = ws
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def parse_runbook_sections(
    runbooks_dir: Path,
    chunk_size: int = 0,
    chunk_overlap: int = 0,
) -> list[RunbookSection]:
    """Parse all Markdown runbooks into sections with deterministic section IDs.

    When chunk_size == 0 (default), preserves one section per `## ` heading so
    citations like `ahu#section-1` remain stable. When chunk_size > 0, splits
    each section into overlapping chunks while preserving `parent_section_id`.
    """
    raw_sections: list[RunbookSection] = []
    for rb_path in sorted(runbooks_dir.glob("*.md")):
        asset_type = rb_path.stem.lower().strip()
        content = rb_path.read_text(encoding="utf-8")
        current_title: str | None = None
        current_lines: list[str] = []
        sec_num = 0

        for line in content.splitlines():
            if line.startswith("## "):
                if current_title is not None and current_lines:
                    sec_num += 1
                    sid = f"{asset_type}#section-{sec_num}"
                    raw_sections.append(
                        RunbookSection(
                            section_id=sid,
                            asset_type=asset_type,
                            title=current_title,
                            content="\n".join(current_lines).strip(),
                            parent_section_id=sid,
                        )
                    )
                current_title = line[3:].strip()
                current_lines = [line]
            elif current_title is not None:
                current_lines.append(line)

        if current_title is not None and current_lines:
            sec_num += 1
            sid = f"{asset_type}#section-{sec_num}"
            raw_sections.append(
                RunbookSection(
                    section_id=sid,
                    asset_type=asset_type,
                    title=current_title,
                    content="\n".join(current_lines).strip(),
                    parent_section_id=sid,
                )
            )

    if chunk_size <= 0:
        return raw_sections

    chunked: list[RunbookSection] = []
    for sec in raw_sections:
        pieces = _chunk_text(sec.content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if len(pieces) == 1:
            chunked.append(sec)
        else:
            for idx, piece in enumerate(pieces, start=1):
                chunked.append(
                    RunbookSection(
                        section_id=f"{sec.section_id}#c{idx}",
                        asset_type=sec.asset_type,
                        title=sec.title,
                        content=piece,
                        parent_section_id=sec.section_id,
                    )
                )
    return chunked


def _safe_collection_name(embed_model: str, chunk_size: int, chunk_overlap: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", embed_model).strip("_")[:40]
    if chunk_size <= 0 and embed_model == DEFAULT_EMBED_MODEL:
        return "opsagent_runbooks"
    return f"opsagent_{slug}_{chunk_size}_{chunk_overlap}"[:63]


class HybridRunbookIndex:
    """ChromaDB + BM25 hybrid index with configurable weighted Reciprocal Rank Fusion."""

    def __init__(
        self,
        runbooks_dir: Path = DEFAULT_RUNBOOKS_DIR,
        chroma_dir: Path | None = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
        chunk_size: int = 0,
        chunk_overlap: int = 0,
    ) -> None:
        self.runbooks_dir = runbooks_dir
        self.embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.last_latency_ms: float = 0.0
        self.sections = parse_runbook_sections(
            runbooks_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.sections_by_id = {s.section_id: s for s in self.sections}
        self.embedder = _get_embedder(embed_model)

        if chroma_dir is not None:
            chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(chroma_dir))
        else:
            self.client = chromadb.EphemeralClient()

        col_name = _safe_collection_name(embed_model, chunk_size, chunk_overlap)
        self.collection = self.client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._sync_chroma()

        # Precompute BM25 corpus per asset_type and globally
        self._bm25_by_type: dict[str, tuple[list[RunbookSection], BM25Okapi]] = {}
        by_type: dict[str, list[RunbookSection]] = {}
        for sec in self.sections:
            by_type.setdefault(sec.asset_type, []).append(sec)
        for atype, secs in by_type.items():
            tokens = [re.findall(r"\w+", f"{s.title} {s.content}".lower()) for s in secs]
            self._bm25_by_type[atype] = (secs, BM25Okapi(tokens))

        all_tokens = [re.findall(r"\w+", f"{s.title} {s.content}".lower()) for s in self.sections]
        self._bm25_all = (self.sections, BM25Okapi(all_tokens)) if self.sections else ([], None)

    def _sync_chroma(self) -> None:
        if not self.sections:
            return
        ids = [s.section_id for s in self.sections]
        docs = [f"{s.title}\n{s.content}" for s in self.sections]
        metas = [
            {
                "asset_type": s.asset_type,
                "title": s.title,
                "parent_section_id": s.parent_section_id or s.section_id,
            }
            for s in self.sections
        ]
        embeddings = self.embedder.encode(docs, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)

    def retrieve(
        self,
        asset_type: str,
        query: str,
        top_k: int = 2,
        mode: str = "hybrid",
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k runbook sections using bm25, vector, or weighted hybrid RRF."""
        if not self.sections:
            return []

        t0 = time.perf_counter()
        clean_type = asset_type.lower().strip()
        use_filter = clean_type in self._bm25_by_type

        # 1. BM25 ranking
        if use_filter:
            bm25_secs, bm25_model = self._bm25_by_type[clean_type]
        else:
            bm25_secs, bm25_model = self._bm25_all

        q_tokens = re.findall(r"\w+", query.lower()) or ["troubleshooting", "maintenance"]
        bm25_scores = bm25_model.get_scores(q_tokens) if bm25_model else []
        bm25_ranked = sorted(
            range(len(bm25_secs)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        bm25_ranks = {bm25_secs[idx].section_id: rank + 1 for rank, idx in enumerate(bm25_ranked)}

        # 2. Vector ranking via ChromaDB
        q_emb = self.embedder.encode([query or "troubleshooting"], normalize_embeddings=True).tolist()
        n_results = len(bm25_secs)
        where_clause = {"asset_type": clean_type} if use_filter else None
        vec_res = self.collection.query(
            query_embeddings=q_emb,
            n_results=max(1, n_results),
            where=where_clause,
        )
        vec_ids = vec_res["ids"][0] if vec_res and vec_res.get("ids") else []
        vec_ranks = {sec_id: rank + 1 for rank, sec_id in enumerate(vec_ids)}

        # 3. Combine according to mode
        candidate_ids = [s.section_id for s in bm25_secs]
        scored: list[tuple[str, float]] = []
        for sec_id in candidate_ids:
            r_bm25 = bm25_ranks.get(sec_id, len(candidate_ids) + 1)
            r_vec = vec_ranks.get(sec_id, len(candidate_ids) + 1)
            if mode == "bm25":
                score = 1.0 / (rrf_k + r_bm25)
            elif mode == "vector":
                score = 1.0 / (rrf_k + r_vec)
            else:  # weighted hybrid RRF
                score = (bm25_weight / (rrf_k + r_bm25)) + (vector_weight / (rrf_k + r_vec))
            scored.append((sec_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[dict[str, Any]] = []
        for sec_id, score in scored[:top_k]:
            sec = self.sections_by_id[sec_id]
            results.append(
                {
                    "section_id": sec.section_id,
                    "parent_section_id": sec.parent_section_id or sec.section_id,
                    "asset_type": sec.asset_type,
                    "title": sec.title,
                    "content": sec.content,
                    "rrf_score": round(score, 6),
                    "bm25_rank": bm25_ranks.get(sec_id),
                    "vector_rank": vec_ranks.get(sec_id),
                }
            )
        METRICS.record_retrieval(latency_ms=self.last_latency_ms, num_docs=len(results))
        return results


def get_runbook_index(
    runbooks_dir: Path | None = None,
    chroma_dir: Path | None = None,
    embed_model: str | None = None,
    chunk_size: int = 0,
    chunk_overlap: int = 0,
) -> HybridRunbookIndex:
    """Return cached HybridRunbookIndex for the target directories and index config."""
    rb_dir = (runbooks_dir or DEFAULT_RUNBOOKS_DIR).resolve()
    env_chroma = os.environ.get("OPSAGENT_CHROMA_DIR")
    c_dir = (
        chroma_dir.resolve()
        if chroma_dir
        else (Path(env_chroma).resolve() if env_chroma else DEFAULT_CHROMA_DIR.resolve())
    )
    model_name = embed_model or os.environ.get("OPSAGENT_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    cache_key = f"{rb_dir}::{c_dir}::{model_name}::{chunk_size}::{chunk_overlap}"
    if cache_key not in _INDEX_CACHE:
        _INDEX_CACHE[cache_key] = HybridRunbookIndex(
            runbooks_dir=rb_dir,
            chroma_dir=c_dir,
            embed_model=model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return _INDEX_CACHE[cache_key]
