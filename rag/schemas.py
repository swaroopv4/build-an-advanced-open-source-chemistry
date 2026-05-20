from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


FileType = Literal["pdf", "mol2", "cif", "unknown"]
ContentType = Literal["text", "table", "figure_caption", "mol2_summary", "cif_summary"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SourceRef(BaseModel):
    file_id: str
    file_name: str
    file_type: FileType
    page: int | None = None
    section: str | None = None
    content_type: ContentType | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def label(self) -> str:
        bits = [self.file_name]
        if self.page is not None:
            bits.append(f"p. {self.page}")
        if self.section:
            bits.append(self.section)
        return ", ".join(bits)


class Chunk(BaseModel):
    chunk_id: str
    file_id: str
    file_name: str
    file_type: FileType
    content_type: ContentType
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    linked_file_ids: list[str] = Field(default_factory=list)
    source: SourceRef


class ParsedFile(BaseModel):
    file_id: str
    file_name: str
    file_type: FileType
    doc_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    content: dict[str, Any] = Field(default_factory=dict)
    chunks: list[Chunk] = Field(default_factory=list)


class Relationship(BaseModel):
    source_file_id: str
    target_file_id: str
    relationship_type: Literal[
        "same_compound",
        "mentioned_in_paper",
        "supporting_structure",
        "uncertain",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    dense_score: float = 0.0
    keyword_score: float = 0.0
    rerank_score: float | None = None
    retrieval_stage: str = "hybrid"


class AnswerResult(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    citations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class EvaluationScores(BaseModel):
    semantic_score: float
    factual_score: float
    citation_score: float
    missing_facts: list[str] = Field(default_factory=list)
    hallucinated_facts: list[str] = Field(default_factory=list)
    retrieval_quality: float
    overall: float


class EvaluationRecord(BaseModel):
    question: str
    expected_answer: str
    model_answer: str
    retrieved_chunks: list[dict[str, Any]]
    scores: EvaluationScores
    failure_analysis: str
    expected_source: str | None = None
    rubric: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)


class CorrectionRecord(BaseModel):
    question: str
    bad_answer: str
    corrected_answer: str
    user_feedback: str
    correct_sources: list[str] = Field(default_factory=list)
    incorrect_sources: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)
