from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from rag.retrieval import RetrievalPipeline
from rag.schemas import AnswerResult, RetrievedChunk


SYSTEM_PROMPT = (
    "You are a chemistry RAG assistant. Answer from retrieved context by default. "
    "Cite file names and page numbers when available. If evidence is missing, say so."
)


@dataclass
class ChemistryRAGAssistant:
    retriever: RetrievalPipeline
    llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    use_local_llm: bool = False
    max_context_chars: int = 6000
    _pipeline: Any = None

    def answer(self, question: str, top_k: int = 8, allow_general_reasoning: bool = False) -> AnswerResult:
        hits = self.retriever.retrieve(question, top_k=top_k)
        context = pack_context(hits, self.max_context_chars)
        if self.use_local_llm:
            answer_text = self._generate_with_local_llm(question, context, allow_general_reasoning)
        else:
            answer_text = self._generate_extractive(question, hits)
        citations = [hit.chunk.source.label() for hit in hits[:5]]
        limitations = []
        if not hits:
            limitations.append("No relevant uploaded source context was retrieved.")
        if "not found" in answer_text.lower() or "missing" in answer_text.lower():
            limitations.append("The uploaded context may not contain enough evidence for a complete answer.")
        return AnswerResult(
            question=question,
            answer=answer_text,
            retrieved_chunks=hits,
            citations=list(dict.fromkeys(citations)),
            limitations=limitations,
        )

    def _generate_with_local_llm(self, question: str, context: str, allow_general_reasoning: bool) -> str:
        try:
            from transformers import pipeline

            if self._pipeline is None:
                token = os.getenv("HUGGINGFACE_TOKEN") or None
                self._pipeline = pipeline(
                    "text-generation",
                    model=self.llm_model_name,
                    device_map="auto",
                    token=token,
                    max_new_tokens=500,
                    do_sample=False,
                )
            prompt = (
                f"{SYSTEM_PROMPT}\n"
                f"General chemistry reasoning allowed: {allow_general_reasoning}\n\n"
                f"Retrieved context:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer with: direct answer, evidence/source bullets, limitations if needed."
            )
            generated = self._pipeline(prompt)[0]["generated_text"]
            return generated[len(prompt) :].strip() or self._generate_extractive(question, [])
        except Exception as exc:
            return f"Local LLM generation failed ({exc}).\n\n{self._generate_extractive(question, [])}"

    def _generate_extractive(self, question: str, hits: list[RetrievedChunk]) -> str:
        if not hits:
            return "I could not find enough evidence in the uploaded files to answer from source context."
        relevant_sentences = []
        query_terms = set(re.findall(r"[A-Za-z0-9_.+\-]+", question.lower()))
        for hit in hits[:5]:
            sentences = re.split(r"(?<=[.!?])\s+", hit.chunk.text)
            best = sorted(
                sentences,
                key=lambda s: len(query_terms & set(re.findall(r"[A-Za-z0-9_.+\-]+", s.lower()))),
                reverse=True,
            )
            if best and best[0].strip():
                relevant_sentences.append((best[0].strip(), hit.chunk.source.label()))
        bullets = "\n".join(f"- {sentence} [{source}]" for sentence, source in relevant_sentences[:4])
        return (
            "Based on the retrieved uploaded sources, the strongest relevant evidence is:\n"
            f"{bullets}\n\n"
            "A local instruct model can be enabled in Colab for a more synthesized answer."
        )


def pack_context(hits: list[RetrievedChunk], max_chars: int = 6000) -> str:
    packed = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        label = hit.chunk.source.label()
        block = f"[{i}] {label}\n{hit.chunk.text}\n"
        if used + len(block) > max_chars:
            break
        packed.append(block)
        used += len(block)
    return "\n".join(packed)
