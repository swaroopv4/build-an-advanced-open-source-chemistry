from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rag.indexes import HybridIndex
from rag.schemas import RetrievedChunk
from rag.utils import extract_formulas


@dataclass
class RetrievalPipeline:
    index: HybridIndex
    reranker_model_name: str = "BAAI/bge-reranker-base"
    use_reranker: bool = False
    _reranker: Any = None

    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        query_type = classify_query(query)
        expanded_queries = expand_query(query)
        file_types = file_types_for_query_type(query_type)
        combined: dict[str, RetrievedChunk] = {}
        for variant in expanded_queries:
            for hit in self.index.query(variant, top_k=top_k * 2, file_types=file_types):
                existing = combined.get(hit.chunk.chunk_id)
                if existing is None or hit.score > existing.score:
                    combined[hit.chunk.chunk_id] = hit

        hits = sorted(combined.values(), key=lambda item: item.score, reverse=True)
        hits = self._relationship_expand(hits, query=query, max_extra=top_k)
        hits = self._rerank(query, hits)
        return hits[:top_k]

    def _relationship_expand(self, hits: list[RetrievedChunk], query: str, max_extra: int) -> list[RetrievedChunk]:
        file_ids = [hit.chunk.file_id for hit in hits[: max(3, max_extra // 2)]]
        neighbors = self.index.relationship_neighbors(file_ids)
        if not neighbors:
            return hits
        expanded = self.index.query(query, top_k=max_extra, linked_file_ids=list(neighbors))
        known = {hit.chunk.chunk_id for hit in hits}
        for hit in expanded:
            if hit.chunk.chunk_id not in known:
                hit.retrieval_stage = "relationship_expansion"
                hit.score *= 0.92
                hits.append(hit)
                known.add(hit.chunk.chunk_id)
        return sorted(hits, key=lambda item: item.score, reverse=True)

    def _rerank(self, query: str, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if self.use_reranker:
            try:
                from sentence_transformers import CrossEncoder

                if self._reranker is None:
                    self._reranker = CrossEncoder(self.reranker_model_name)
                pairs = [(query, hit.chunk.text) for hit in hits]
                scores = self._reranker.predict(pairs)
                for hit, score in zip(hits, scores):
                    hit.rerank_score = float(score)
                    hit.score = 0.35 * hit.score + 0.65 * float(score)
                return sorted(hits, key=lambda item: item.score, reverse=True)
            except Exception:
                self.use_reranker = False
        query_terms = set(re.findall(r"[A-Za-z0-9_.+\-]+", query.lower()))
        for hit in hits:
            text_terms = set(re.findall(r"[A-Za-z0-9_.+\-]+", hit.chunk.text.lower()))
            overlap = len(query_terms & text_terms) / max(len(query_terms), 1)
            hit.rerank_score = overlap
            hit.score = 0.7 * hit.score + 0.3 * overlap
        return sorted(hits, key=lambda item: item.score, reverse=True)


def classify_query(query: str) -> str:
    q = query.lower()
    if any(term in q for term in ["mol2", "atom", "bond", "charge", "molecular weight", "descriptor"]):
        return "molecule_structure"
    if any(term in q for term in ["cif", "crystal", "lattice", "space group", "density", "unit cell"]):
        return "crystal_structure"
    if any(term in q for term in ["compare", "versus", "vs", "difference", "relationship"]):
        return "comparison"
    if any(term in q for term in ["table", "data", "value", "trend", "graph"]):
        return "table_data"
    if any(term in q for term in ["linked", "paper and", "cross", "supporting"]):
        return "cross_document"
    return "paper_question"


def expand_query(query: str) -> list[str]:
    variants = [query]
    formulas = extract_formulas(query)
    for formula in formulas:
        spaced = re.sub(r"([A-Z][a-z]?)(\d*)", r"\1 \2 ", formula).strip()
        variants.append(f"{query} {spaced}")
    chemistry_terms = {
        "space group": "symmetry crystallographic group",
        "molecular weight": "molecular mass formula",
        "bond": "connectivity atom pair bond type",
        "lattice": "unit cell parameters a b c alpha beta gamma",
    }
    lower = query.lower()
    for key, expansion in chemistry_terms.items():
        if key in lower:
            variants.append(f"{query} {expansion}")
    return list(dict.fromkeys(variants))


def file_types_for_query_type(query_type: str) -> list[str] | None:
    if query_type == "molecule_structure":
        return ["mol2", "pdf"]
    if query_type == "crystal_structure":
        return ["cif", "pdf"]
    if query_type == "table_data":
        return ["pdf"]
    return None
