from __future__ import annotations

import json
from pathlib import Path

from rag.utils import read_jsonl


SYSTEM = "You are a chemistry RAG assistant. Answer from retrieved evidence and cite sources."


def export_sft(
    corrections_path: str | Path = "data/evals/corrections.jsonl",
    output_path: str | Path = "data/evals/sft_dataset.jsonl",
) -> int:
    rows = read_jsonl(corrections_path)
    return _write_jsonl(
        [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["corrected_answer"]},
                ]
            }
            for row in rows
            if row.get("corrected_answer")
        ],
        output_path,
    )


def export_retrieval_training(
    corrections_path: str | Path = "data/evals/corrections.jsonl",
    output_path: str | Path = "data/evals/retrieval_dataset.jsonl",
) -> int:
    rows = read_jsonl(corrections_path)
    return _write_jsonl(
        [
            {
                "query": row["question"],
                "positive_chunks": row.get("correct_sources", []),
                "negative_chunks": row.get("incorrect_sources", []),
            }
            for row in rows
        ],
        output_path,
    )


def export_preference(
    corrections_path: str | Path = "data/evals/corrections.jsonl",
    output_path: str | Path = "data/evals/preference_dataset.jsonl",
) -> int:
    rows = read_jsonl(corrections_path)
    return _write_jsonl(
        [
            {
                "prompt": row["question"],
                "chosen": row["corrected_answer"],
                "rejected": row["bad_answer"],
            }
            for row in rows
            if row.get("corrected_answer") and row.get("bad_answer")
        ],
        output_path,
    )


def export_all() -> dict[str, int]:
    return {
        "sft": export_sft(),
        "retrieval": export_retrieval_training(),
        "preference": export_preference(),
    }


def _write_jsonl(rows: list[dict], output_path: str | Path) -> int:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
