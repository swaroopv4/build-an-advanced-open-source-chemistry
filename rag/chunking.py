from __future__ import annotations

from rag.schemas import Chunk, ParsedFile, Relationship


def collect_chunks(parsed_files: list[ParsedFile], relationships: list[Relationship] | None = None) -> list[Chunk]:
    linked: dict[str, set[str]] = {}
    for rel in relationships or []:
        linked.setdefault(rel.source_file_id, set()).add(rel.target_file_id)
        linked.setdefault(rel.target_file_id, set()).add(rel.source_file_id)

    chunks: list[Chunk] = []
    for parsed in parsed_files:
        for chunk in parsed.chunks:
            chunk.linked_file_ids = sorted(set(chunk.linked_file_ids) | linked.get(chunk.file_id, set()))
            chunks.append(chunk)
    return chunks
