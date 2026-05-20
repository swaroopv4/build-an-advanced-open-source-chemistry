from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rag.answering import ChemistryRAGAssistant
from rag.schemas import AnswerResult, EvaluationRecord, EvaluationScores
from rag.utils import append_jsonl


class SimpleEvaluator:
    def __init__(self, assistant: ChemistryRAGAssistant, eval_path: str | Path = "data/evals/eval_results.jsonl") -> None:
        self.assistant = assistant
        self.eval_path = Path(eval_path)

    def evaluate(
        self,
        question: str,
        expected_answer: str,
        expected_source: str | None = None,
        rubric: str | None = None,
    ) -> EvaluationRecord:
        answer_result = self.assistant.answer(question)
        record = score_answer(question, expected_answer, answer_result, expected_source=expected_source, rubric=rubric)
        append_jsonl(record.model_dump(mode="json"), self.eval_path)
        return record


def score_answer(
    question: str,
    expected_answer: str,
    answer_result: AnswerResult,
    expected_source: str | None = None,
    rubric: str | None = None,
) -> EvaluationRecord:
    answer = answer_result.answer
    semantic = SequenceMatcher(None, normalize(expected_answer), normalize(answer)).ratio()
    expected_facts = fact_tokens(expected_answer)
    answer_facts = fact_tokens(answer)
    missing = sorted(expected_facts - answer_facts)
    hallucinated = sorted(answer_facts - expected_facts)[:20]
    factual = 1.0 - (len(missing) / max(len(expected_facts), 1))
    citation_score = 0.0
    if expected_source:
        citation_score = 1.0 if expected_source.lower() in " ".join(answer_result.citations).lower() else 0.0
    else:
        citation_score = 1.0 if answer_result.citations else 0.5
    retrieval_quality = min(len(answer_result.retrieved_chunks) / 5, 1.0)
    overall = 0.35 * semantic + 0.3 * factual + 0.2 * citation_score + 0.15 * retrieval_quality
    analysis = []
    if missing:
        analysis.append(f"Missing expected facts: {', '.join(missing[:10])}.")
    if hallucinated:
        analysis.append(f"Potential extra facts to inspect: {', '.join(hallucinated[:10])}.")
    if expected_source and citation_score < 1:
        analysis.append("Expected source was not cited.")
    return EvaluationRecord(
        question=question,
        expected_answer=expected_answer,
        model_answer=answer,
        retrieved_chunks=[
            {
                "chunk_id": hit.chunk.chunk_id,
                "file_name": hit.chunk.file_name,
                "source": hit.chunk.source.label(),
                "score": hit.score,
                "text_preview": hit.chunk.text[:300],
            }
            for hit in answer_result.retrieved_chunks
        ],
        scores=EvaluationScores(
            semantic_score=round(semantic, 3),
            factual_score=round(factual, 3),
            citation_score=round(citation_score, 3),
            missing_facts=missing,
            hallucinated_facts=hallucinated,
            retrieval_quality=round(retrieval_quality, 3),
            overall=round(overall, 3),
        ),
        failure_analysis=" ".join(analysis) or "No obvious failure detected by the simple evaluator.",
        expected_source=expected_source,
        rubric=rubric,
    )


def save_correction(
    question: str,
    bad_answer: str,
    corrected_answer: str,
    user_feedback: str,
    correct_sources: list[str] | None = None,
    incorrect_sources: list[str] | None = None,
    path: str | Path = "data/evals/corrections.jsonl",
) -> dict[str, Any]:
    from rag.schemas import CorrectionRecord

    record = CorrectionRecord(
        question=question,
        bad_answer=bad_answer,
        corrected_answer=corrected_answer,
        user_feedback=user_feedback,
        correct_sources=correct_sources or [],
        incorrect_sources=incorrect_sources or [],
    )
    append_jsonl(record.model_dump(mode="json"), path)
    return record.model_dump(mode="json")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def fact_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"\b(?:[A-Z][a-z]?\d*|[a-zA-Z]{4,}|\d+(?:\.\d+)?)\b", text))
    stop = {"with", "from", "that", "this", "were", "have", "answer", "source", "based"}
    return {token.lower() for token in tokens if token.lower() not in stop}
