from __future__ import annotations

import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:  # pragma: no cover - exercised in minimal Colab/runtime installs
    TfidfVectorizer = None
    cosine_similarity = None

from rag.schemas import Chunk, Relationship, RetrievedChunk


TOKEN_RE = re.compile(r"[A-Za-z0-9_.+\-]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


@dataclass
class HybridIndex:
    chunks: list[Chunk] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    use_sentence_transformers: bool = True
    _embedder: Any = None
    _dense_embeddings: Any = None
    _tfidf: Any = None
    _tfidf_matrix: Any = None
    _bm25_doc_tokens: list[list[str]] = field(default_factory=list)
    _idf: dict[str, float] = field(default_factory=dict)

    def build(self, chunks: list[Chunk], relationships: list[Relationship] | None = None) -> "HybridIndex":
        self.chunks = chunks
        self.relationships = relationships or []
        texts = [chunk.text for chunk in chunks]
        self._build_dense(texts)
        self._build_bm25(texts)
        return self

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "chunks": [chunk.model_dump(mode="json") for chunk in self.chunks],
            "relationships": [rel.model_dump(mode="json") for rel in self.relationships],
            "embedding_model_name": self.embedding_model_name,
            "use_sentence_transformers": False,
            "tfidf": self._tfidf,
            "tfidf_matrix": self._tfidf_matrix,
            "bm25_doc_tokens": self._bm25_doc_tokens,
            "idf": self._idf,
        }
        with p.open("wb") as f:
            pickle.dump(state, f)

    def query(
        self,
        query: str,
        top_k: int = 8,
        file_types: list[str] | None = None,
        linked_file_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        candidate_indices = self._candidate_indices(file_types=file_types, linked_file_ids=linked_file_ids)
        dense = self._dense_scores(query)
        bm25 = self._bm25_scores(query)
        results = []
        for idx in candidate_indices:
            score = 0.55 * dense[idx] + 0.45 * bm25[idx]
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=float(score),
                    dense_score=float(dense[idx]),
                    keyword_score=float(bm25[idx]),
                )
            )
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

    def relationship_neighbors(self, file_ids: list[str]) -> set[str]:
        ids = set(file_ids)
        neighbors: set[str] = set()
        for rel in self.relationships:
            if rel.source_file_id in ids:
                neighbors.add(rel.target_file_id)
            if rel.target_file_id in ids:
                neighbors.add(rel.source_file_id)
        return neighbors

    def _candidate_indices(self, file_types: list[str] | None, linked_file_ids: list[str] | None) -> list[int]:
        linked = set(linked_file_ids or [])
        indices = []
        for idx, chunk in enumerate(self.chunks):
            if file_types and chunk.file_type not in file_types:
                continue
            if linked and chunk.file_id not in linked and not (set(chunk.linked_file_ids) & linked):
                continue
            indices.append(idx)
        return indices

    def _build_dense(self, texts: list[str]) -> None:
        if self.use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.embedding_model_name)
                self._dense_embeddings = self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                return
            except Exception:
                self._embedder = None
        if TfidfVectorizer is not None:
            self._tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, min_df=1)
            self._tfidf_matrix = self._tfidf.fit_transform(texts)

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._embedder is not None and self._dense_embeddings is not None:
            q = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            scores = np.matmul(self._dense_embeddings, q[0])
            return _normalize(scores)
        if self._tfidf is None or self._tfidf_matrix is None or cosine_similarity is None:
            return self._token_overlap_scores(query)
        q = self._tfidf.transform([query])
        return _normalize(cosine_similarity(self._tfidf_matrix, q).ravel())

    def _token_overlap_scores(self, query: str) -> np.ndarray:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return np.zeros(len(self.chunks))
        scores = []
        for chunk in self.chunks:
            chunk_tokens = set(tokenize(chunk.text))
            scores.append(len(query_tokens & chunk_tokens) / max(len(query_tokens), 1))
        return _normalize(np.array(scores))

    def _build_bm25(self, texts: list[str]) -> None:
        self._bm25_doc_tokens = [tokenize(text) for text in texts]
        doc_count = len(self._bm25_doc_tokens)
        df: dict[str, int] = {}
        for tokens in self._bm25_doc_tokens:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        self._idf = {token: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5)) for token, freq in df.items()}

    def _bm25_scores(self, query: str) -> np.ndarray:
        query_tokens = tokenize(query)
        if not query_tokens:
            return np.zeros(len(self.chunks))
        avgdl = np.mean([len(tokens) for tokens in self._bm25_doc_tokens]) if self._bm25_doc_tokens else 0.0
        k1, b = 1.5, 0.75
        scores = []
        for tokens in self._bm25_doc_tokens:
            freqs = {token: tokens.count(token) for token in set(tokens)}
            score = 0.0
            dl = len(tokens)
            for token in query_tokens:
                if token not in freqs:
                    continue
                idf = self._idf.get(token, 0.0)
                tf = freqs[token]
                denom = tf + k1 * (1 - b + b * dl / (avgdl or 1))
                score += idf * tf * (k1 + 1) / denom
            scores.append(score)
        return _normalize(np.array(scores))


def _normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores
    min_score = float(scores.min())
    max_score = float(scores.max())
    if max_score - min_score < 1e-12:
        return np.zeros_like(scores)
    return (scores - min_score) / (max_score - min_score)
