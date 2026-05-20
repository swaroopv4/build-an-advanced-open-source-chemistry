from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from evaluators.export import export_all
from evaluators.simple import SimpleEvaluator, save_correction
from rag.answering import ChemistryRAGAssistant
from rag.chunking import collect_chunks
from rag.indexes import HybridIndex
from rag.ingestion import IngestionPipeline
from rag.linking import build_relationships
from rag.retrieval import RetrievalPipeline
from rag.schemas import ParsedFile, Relationship


load_dotenv()

STATE: dict[str, Any] = {
    "parsed_files": [],
    "relationships": [],
    "chunks": [],
    "index": None,
    "assistant": None,
    "last_answer": "",
    "last_question": "",
}


def _path_from_gradio_file(file_obj: Any) -> Path:
    if isinstance(file_obj, str):
        return Path(file_obj)
    if hasattr(file_obj, "name"):
        return Path(file_obj.name)
    if isinstance(file_obj, dict) and "path" in file_obj:
        return Path(file_obj["path"])
    raise ValueError(f"Unsupported uploaded file object: {type(file_obj)}")


def upload_and_process(files: list[Any], use_sentence_transformers: bool, use_reranker: bool, use_local_llm: bool) -> tuple[str, str]:
    if not files:
        return "Upload at least one PDF, MOL2, or CIF file.", "[]"
    paths = [_path_from_gradio_file(file_obj) for file_obj in files]
    pipeline = IngestionPipeline()
    parsed_files: list[ParsedFile] = pipeline.ingest_paths(paths, copy_to_raw=True)
    relationships = build_relationships(parsed_files)
    chunks = collect_chunks(parsed_files, relationships)
    index = HybridIndex(use_sentence_transformers=use_sentence_transformers).build(chunks, relationships)
    retriever = RetrievalPipeline(index=index, use_reranker=use_reranker)
    assistant = ChemistryRAGAssistant(retriever=retriever, use_local_llm=use_local_llm)

    STATE.update(
        {
            "parsed_files": parsed_files,
            "relationships": relationships,
            "chunks": chunks,
            "index": index,
            "assistant": assistant,
        }
    )
    status = (
        f"Processed {len(parsed_files)} files, created {len(chunks)} chunks, "
        f"and detected {len(relationships)} relationships."
    )
    return status, relationships_json(relationships)


def relationships_json(relationships: list[Relationship] | None = None) -> str:
    relationships = relationships if relationships is not None else STATE["relationships"]
    return json.dumps([rel.model_dump(mode="json") for rel in relationships], indent=2)


def update_relationships(raw_json: str) -> str:
    try:
        rows = json.loads(raw_json or "[]")
        relationships = [Relationship(**row) for row in rows]
        STATE["relationships"] = relationships
        STATE["chunks"] = collect_chunks(STATE["parsed_files"], relationships)
        if STATE["chunks"]:
            STATE["index"] = HybridIndex().build(STATE["chunks"], relationships)
            STATE["assistant"] = ChemistryRAGAssistant(retriever=RetrievalPipeline(index=STATE["index"]))
        return f"Saved {len(relationships)} relationship records."
    except Exception as exc:
        return f"Could not update relationships: {exc}"


def ask(question: str, top_k: int, allow_general_reasoning: bool) -> tuple[str, str]:
    assistant = STATE.get("assistant")
    if assistant is None:
        return "Process files before asking questions.", "[]"
    result = assistant.answer(question, top_k=int(top_k), allow_general_reasoning=allow_general_reasoning)
    STATE["last_question"] = question
    STATE["last_answer"] = result.answer
    sources = [
        {
            "source": hit.chunk.source.label(),
            "score": round(hit.score, 3),
            "content_type": hit.chunk.content_type,
            "text_preview": hit.chunk.text[:500],
        }
        for hit in result.retrieved_chunks
    ]
    answer = result.answer
    if result.citations:
        answer += "\n\nEvidence/source bullets:\n" + "\n".join(f"- {citation}" for citation in result.citations)
    if result.limitations:
        answer += "\n\nLimitations/uncertainty:\n" + "\n".join(f"- {item}" for item in result.limitations)
    return answer, json.dumps(sources, indent=2)


def evaluate(question: str, expected_answer: str, expected_source: str, rubric: str) -> str:
    assistant = STATE.get("assistant")
    if assistant is None:
        return "Process files before running evaluation."
    evaluator = SimpleEvaluator(assistant)
    record = evaluator.evaluate(
        question=question,
        expected_answer=expected_answer,
        expected_source=expected_source or None,
        rubric=rubric or None,
    )
    return json.dumps(record.model_dump(mode="json"), indent=2)


def save_feedback(
    question: str,
    bad_answer: str,
    corrected_answer: str,
    feedback: str,
    correct_sources: str,
    incorrect_sources: str,
) -> str:
    correct = [item.strip() for item in (correct_sources or "").splitlines() if item.strip()]
    incorrect = [item.strip() for item in (incorrect_sources or "").splitlines() if item.strip()]
    record = save_correction(
        question=question or STATE.get("last_question", ""),
        bad_answer=bad_answer or STATE.get("last_answer", ""),
        corrected_answer=corrected_answer,
        user_feedback=feedback,
        correct_sources=correct,
        incorrect_sources=incorrect,
    )
    return json.dumps(record, indent=2)


def export_datasets() -> str:
    counts = export_all()
    return json.dumps(counts, indent=2)


with gr.Blocks(title="Open Chemistry RAG") as demo:
    gr.Markdown("# Open Chemistry RAG")
    with gr.Tab("Upload & Process"):
        files = gr.File(file_count="multiple", label="Upload PDFs, MOL2 files, and CIF files")
        use_st = gr.Checkbox(value=False, label="Use sentence-transformers embeddings")
        use_reranker = gr.Checkbox(value=False, label="Use cross-encoder reranker")
        use_llm = gr.Checkbox(value=False, label="Use local Hugging Face instruct model")
        process_btn = gr.Button("Process files", variant="primary")
        process_status = gr.Textbox(label="Status")
        relationships_view = gr.Code(label="Detected relationships", language="json")
        process_btn.click(
            upload_and_process,
            inputs=[files, use_st, use_reranker, use_llm],
            outputs=[process_status, relationships_view],
        )

    with gr.Tab("Chat"):
        question = gr.Textbox(label="Question", lines=2)
        top_k = gr.Slider(3, 15, value=8, step=1, label="Retrieved chunks")
        allow_general = gr.Checkbox(value=False, label="Allow general chemistry reasoning if uploaded evidence is incomplete")
        ask_btn = gr.Button("Ask", variant="primary")
        answer = gr.Markdown(label="Answer")
        retrieved = gr.Code(label="Retrieved sources", language="json")
        ask_btn.click(ask, inputs=[question, top_k, allow_general], outputs=[answer, retrieved])

    with gr.Tab("File Relationships"):
        rel_json = gr.Code(value=relationships_json, label="Edit relationships JSON", language="json")
        save_rel = gr.Button("Save relationship overrides")
        rel_status = gr.Textbox(label="Status")
        save_rel.click(update_relationships, inputs=[rel_json], outputs=[rel_status])

    with gr.Tab("Evaluation"):
        eval_question = gr.Textbox(label="Question", lines=2)
        expected = gr.Textbox(label="Expected answer", lines=4)
        expected_source = gr.Textbox(label="Optional expected source file/page")
        rubric = gr.Textbox(label="Optional rubric", lines=3)
        eval_btn = gr.Button("Run evaluation", variant="primary")
        eval_output = gr.Code(label="Evaluation record", language="json")
        eval_btn.click(evaluate, inputs=[eval_question, expected, expected_source, rubric], outputs=[eval_output])

    with gr.Tab("Feedback Dataset Export"):
        fb_question = gr.Textbox(label="Question", lines=2)
        bad_answer = gr.Textbox(label="Bad answer", lines=4)
        corrected = gr.Textbox(label="Corrected answer", lines=4)
        feedback = gr.Textbox(label="Why was it wrong?", lines=3)
        correct_sources = gr.Textbox(label="Correct sources, one per line", lines=3)
        incorrect_sources = gr.Textbox(label="Incorrect retrieved sources, one per line", lines=3)
        save_fb = gr.Button("Save correction")
        export_btn = gr.Button("Export SFT, retrieval, and preference datasets")
        fb_output = gr.Code(label="Output", language="json")
        save_fb.click(
            save_feedback,
            inputs=[fb_question, bad_answer, corrected, feedback, correct_sources, incorrect_sources],
            outputs=[fb_output],
        )
        export_btn.click(export_datasets, outputs=[fb_output])


if __name__ == "__main__":
    demo.launch(share=False)
