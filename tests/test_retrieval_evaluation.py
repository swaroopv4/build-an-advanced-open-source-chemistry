from pathlib import Path

from evaluators.simple import score_answer, save_correction
from rag.answering import ChemistryRAGAssistant
from rag.indexes import HybridIndex
from rag.retrieval import RetrievalPipeline
from rag.schemas import AnswerResult, Chunk, SourceRef


def _chunk(chunk_id: str, text: str, file_type: str = "pdf") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        file_id=f"{chunk_id}_file",
        file_name=f"{chunk_id}.{file_type}",
        file_type=file_type,
        content_type="text" if file_type == "pdf" else f"{file_type}_summary",
        text=text,
        metadata={},
        source=SourceRef(file_id=f"{chunk_id}_file", file_name=f"{chunk_id}.{file_type}", file_type=file_type, page=1),
    )


def test_retrieval_pipeline_returns_relevant_chunk() -> None:
    chunks = [
        _chunk("a", "The NaCl crystal has a cubic lattice and F m -3 m space group.", "cif"),
        _chunk("b", "Unrelated synthesis text about polymers."),
    ]
    index = HybridIndex(use_sentence_transformers=False).build(chunks, [])
    hits = RetrievalPipeline(index).retrieve("What is the NaCl space group?", top_k=2)
    assert hits
    assert hits[0].chunk.chunk_id == "a"


def test_evaluation_record_saving(tmp_path: Path) -> None:
    chunk = _chunk("answer", "The formula is C2H6O.")
    result = AnswerResult(
        question="What is the formula?",
        answer="The formula is C2H6O.",
        retrieved_chunks=[],
        citations=[chunk.source.label()],
    )
    record = score_answer("What is the formula?", "The formula is C2H6O.", result)
    assert record.scores.overall > 0.5
    out = tmp_path / "corrections.jsonl"
    saved = save_correction(
        "q",
        "bad",
        "good",
        "feedback",
        correct_sources=["source1"],
        incorrect_sources=["source2"],
        path=out,
    )
    assert saved["corrected_answer"] == "good"
    assert out.exists()


def test_assistant_extractive_answer() -> None:
    chunks = [_chunk("ethanol", "Ethanol has formula C2H6O and contains C, H, and O atoms.")]
    index = HybridIndex(use_sentence_transformers=False).build(chunks, [])
    assistant = ChemistryRAGAssistant(RetrievalPipeline(index))
    result = assistant.answer("What formula is reported for ethanol?", top_k=1)
    assert "C2H6O" in result.answer
