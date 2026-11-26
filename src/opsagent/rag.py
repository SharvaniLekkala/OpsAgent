"""Hybrid RAG retriever for equipment troubleshooting runbooks.

Combines sentence-transformers embeddings in ChromaDB with BM25 lexical ranking
via Reciprocal Rank Fusion (RRF), returning stable section IDs for citation.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_RUNBOOKS_DIR = Path(__file__).resolve().parents[2] / "data" / "runbooks"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}
_INDEX_CACHE: dict[str, "HybridRunbookIndex"] = {}


@dataclass
class RunbookSection:
    """Parsed runbook section with stable section_id."""

    section_id: str
    asset_type: str
    title: str
    content: str


def _get_embedder(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    if model_name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


def parse_runbook_sections(runbooks_dir: Path) -> list[RunbookSection]:
    """Parse all Markdown runbooks into sections with deterministic section IDs."""
    sections: list[RunbookSection] = []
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
                    sections.append(
                        RunbookSection(
                            section_id=f"{asset_type}#section-{sec_num}",
                            asset_type=asset_type,
                            title=current_title,
                            content="\n".join(current_lines).strip(),
                        )
                    )
                current_title = line[3:].strip()
                current_lines = [line]
            elif current_title is not None:
                current_lines.append(line)

        if current_title is not None and current_lines:
            sec_num += 1
            sections.append(
                RunbookSection(
                    section_id=f"{asset_type}#section-{sec_num}",
                    asset_type=asset_type,
                    title=current_title,
                    content="\n".join(current_lines).strip(),
                )
            )
    return sections


class HybridRunbookIndex:
    """ChromaDB + BM25 hybrid index with Reciprocal Rank Fusion."""

    def __init__(
        self,
        runbooks_dir: Path = DEFAULT_RUNBOOKS_DIR,
        chroma_dir: Path | None = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.runbooks_dir = runbooks_dir
        self.sections = parse_runbook_sections(runbooks_dir)
        self.sections_by_id = {s.section_id: s for s in self.sections}
        self.embedder = _get_embedder(embed_model)

        # Build ChromaDB collection (persistent if chroma_dir provided, else ephemeral)
        if chroma_dir is not None:
            chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(chroma_dir))
        else:
            self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(
            name="opsagent_runbooks",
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
        metas = [{"asset_type": s.asset_type, "title": s.title} for s in self.sections]
        embeddings = self.embedder.encode(docs, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)

    def retrieve(
        self,
        asset_type: str,
        query: str,
        top_k: int = 2,
        mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k runbook sections using bm25, vector, or hybrid RRF."""
        if not self.sections:
            return []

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
            else:  # hybrid RRF
                score = (1.0 / (rrf_k + r_bm25)) + (1.0 / (rrf_k + r_vec))
            scored.append((sec_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results: list[dict[str, Any]] = []
        for sec_id, score in scored[:top_k]:
            sec = self.sections_by_id[sec_id]
            results.append(
                {
                    "section_id": sec.section_id,
                    "asset_type": sec.asset_type,
                    "title": sec.title,
                    "content": sec.content,
                    "rrf_score": round(score, 6),
                    "bm25_rank": bm25_ranks.get(sec_id),
                    "vector_rank": vec_ranks.get(sec_id),
                }
            )
        return results


def get_runbook_index(
    runbooks_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> HybridRunbookIndex:
    """Return cached HybridRunbookIndex for the target directories."""
    rb_dir = (runbooks_dir or DEFAULT_RUNBOOKS_DIR).resolve()
    env_chroma = os.environ.get("OPSAGENT_CHROMA_DIR")
    c_dir = chroma_dir.resolve() if chroma_dir else (Path(env_chroma).resolve() if env_chroma else DEFAULT_CHROMA_DIR.resolve())
    cache_key = f"{rb_dir}::{c_dir}"
    if cache_key not in _INDEX_CACHE:
        _INDEX_CACHE[cache_key] = HybridRunbookIndex(runbooks_dir=rb_dir, chroma_dir=c_dir)
    return _INDEX_CACHE[cache_key]
