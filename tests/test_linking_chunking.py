from rag.chunking import collect_chunks
from rag.linking import build_relationships
from rag.schemas import Chunk, ParsedFile, SourceRef


def _parsed(file_id: str, file_name: str, file_type: str, metadata: dict, text: str) -> ParsedFile:
    chunk = Chunk(
        chunk_id=f"{file_id}_chunk",
        file_id=file_id,
        file_name=file_name,
        file_type=file_type,
        content_type="text" if file_type == "pdf" else f"{file_type}_summary",
        text=text,
        metadata=metadata,
        source=SourceRef(file_id=file_id, file_name=file_name, file_type=file_type),
    )
    return ParsedFile(
        file_id=file_id,
        file_name=file_name,
        file_type=file_type,
        doc_type="test",
        metadata=metadata,
        chunks=[chunk],
    )


def test_filename_and_formula_relationship() -> None:
    paper = _parsed("p1", "paper_ABC.pdf", "pdf", {"formulas": ["C2H6O"], "title": "ABC"}, "ABC contains C2H6O.")
    mol = _parsed("m1", "ABC.mol2", "mol2", {"formula": "C2H6O", "molecule_name": "ABC"}, "ABC C2H6O")
    relationships = build_relationships([paper, mol])
    assert relationships
    assert relationships[0].relationship_type == "same_compound"
    chunks = collect_chunks([paper, mol], relationships)
    assert "m1" in chunks[0].linked_file_ids
