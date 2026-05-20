from __future__ import annotations

from difflib import SequenceMatcher

from rag.schemas import ParsedFile, Relationship
from rag.utils import normalize_name


def build_relationships(parsed_files: list[ParsedFile], threshold: float = 0.35) -> list[Relationship]:
    relationships: list[Relationship] = []
    for i, left in enumerate(parsed_files):
        for right in parsed_files[i + 1 :]:
            rel = score_relationship(left, right)
            if rel.confidence >= threshold:
                relationships.append(rel)
    return relationships


def score_relationship(left: ParsedFile, right: ParsedFile) -> Relationship:
    evidence: list[str] = []
    confidence = 0.0

    name_score = SequenceMatcher(None, normalize_name(left.file_name), normalize_name(right.file_name)).ratio()
    if name_score >= 0.55:
        confidence += 0.35 * name_score
        evidence.append(f"filename similarity {name_score:.2f}")

    left_formulas = set(_formulas(left))
    right_formulas = set(_formulas(right))
    if left_formulas and right_formulas and left_formulas & right_formulas:
        confidence += 0.45
        evidence.append(f"formula match {', '.join(sorted(left_formulas & right_formulas))}")

    left_names = set(_names(left))
    right_names = set(_names(right))
    if left_names and right_names and left_names & right_names:
        confidence += 0.3
        evidence.append(f"name match {', '.join(sorted(left_names & right_names))}")

    if left.file_type == "pdf" and any(name in _text(left).lower() for name in right_names):
        confidence += 0.25
        evidence.append("paper mentions molecule/material name")
    if right.file_type == "pdf" and any(name in _text(right).lower() for name in left_names):
        confidence += 0.25
        evidence.append("paper mentions molecule/material name")
    if left.file_type == "pdf" and any(formula in _text(left) for formula in right_formulas):
        confidence += 0.3
        evidence.append("paper mentions formula")
    if right.file_type == "pdf" and any(formula in _text(right) for formula in left_formulas):
        confidence += 0.3
        evidence.append("paper mentions formula")

    confidence = min(confidence, 1.0)
    rel_type = "uncertain"
    if left_formulas & right_formulas or left_names & right_names:
        rel_type = "same_compound"
    elif "pdf" in {left.file_type, right.file_type} and confidence >= 0.45:
        rel_type = "mentioned_in_paper"
    elif {"mol2", "cif"} == {left.file_type, right.file_type}:
        rel_type = "supporting_structure"

    return Relationship(
        source_file_id=left.file_id,
        target_file_id=right.file_id,
        relationship_type=rel_type,
        confidence=round(confidence, 3),
        evidence=evidence or ["weak metadata overlap"],
    )


def _formulas(parsed: ParsedFile) -> list[str]:
    values = []
    for key in ("formula", "formulas"):
        value = parsed.metadata.get(key)
        if isinstance(value, list):
            values.extend(value)
        elif value:
            values.append(str(value))
    return [v for v in values if v]


def _names(parsed: ParsedFile) -> list[str]:
    values = [
        parsed.metadata.get("molecule_name"),
        parsed.metadata.get("title"),
        normalize_name(parsed.file_name),
    ]
    return [str(v).lower() for v in values if v and len(str(v)) > 2]


def _text(parsed: ParsedFile) -> str:
    return "\n".join(chunk.text for chunk in parsed.chunks)
