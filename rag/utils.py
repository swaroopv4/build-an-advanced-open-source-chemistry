from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Iterable


CHEMICAL_FORMULA_RE = re.compile(
    r"\b(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,}(?:[+-]\d*)?\b"
)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)


def stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def file_id_for_path(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    h.update(p.name.encode("utf-8", errors="ignore"))
    try:
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    except FileNotFoundError:
        h.update(str(p).encode("utf-8", errors="ignore"))
    return h.hexdigest()[:20]


def detect_file_type(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower().lstrip(".")
    if suffix in {"pdf", "mol2", "cif"}:
        return suffix
    mime, _ = mimetypes.guess_type(p.name)
    if mime == "application/pdf":
        return "pdf"
    return "unknown"


def normalize_name(name: str) -> str:
    stem = Path(name).stem.lower()
    stem = re.sub(r"[_\-.]+", " ", stem)
    stem = re.sub(r"\b(paper|supplement|supporting|si|structure|molecule|mol|crystal)\b", " ", stem)
    return re.sub(r"\s+", " ", stem).strip()


def extract_formulas(text: str) -> list[str]:
    formulas = []
    stopwords = {"PDF", "DOI", "TEM", "SEM", "NMR", "FTIR", "XRD", "UV"}
    for match in CHEMICAL_FORMULA_RE.findall(text or ""):
        if match.upper() in stopwords:
            continue
        if any(ch.isdigit() for ch in match) or len(match) <= 6:
            formulas.append(match)
    return sorted(set(formulas))


def extract_doi(text: str) -> str | None:
    match = DOI_RE.search(text or "")
    return match.group(0) if match else None


def chunk_text(
    text: str,
    max_chars: int = 1200,
    overlap: int = 180,
    min_chars: int = 120,
) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}"
        else:
            if len(current) >= min_chars:
                chunks.append(current.strip())
            tail = current[-overlap:] if overlap and len(current) > overlap else current
            current = f"{tail} {sent}".strip()
    if len(current) >= min_chars or not chunks:
        chunks.append(current.strip())
    return chunks


def safe_json_dump(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flatten(values: Iterable[Iterable[Any]]) -> list[Any]:
    return [item for group in values for item in group]
