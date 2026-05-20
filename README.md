# Open Chemistry RAG

An open-source, local-first chemistry RAG chatbot for Google Colab. It ingests research papers, MOL2 molecular structure files, and CIF crystallographic files; extracts structured metadata; links related files; builds hybrid indexes; answers with source citations; and stores evaluation/correction data for later fine-tuning.

## What It Does

- Batch uploads PDFs, MOL2, and CIF files.
- Parses PDF text, page metadata, tables, and figure captions where possible.
- Parses MOL2 atoms, bonds, charges, formula, molecular weight, and descriptors.
- Parses CIF formula, lattice, space group, sites, cell volume, and density.
- Links papers and structures by filename similarity, formulas, names, and mentions.
- Builds dense-style TF-IDF fallback plus BM25 keyword retrieval by default.
- Optionally enables sentence-transformers embeddings, cross-encoder reranking, and a local Hugging Face instruct model.
- Evaluates answers against expected answers and saves human corrections.
- Exports correction data as SFT, retrieval-training, and preference datasets.

No API keys are hardcoded. Optional cloud/API integrations should be configured through environment variables copied from `.env.example`.

## Colab Quick Start

1. Open `notebooks/chemistry_rag_colab.ipynb` in Google Colab.
2. Run the install cell.
3. Upload PDFs, `.mol2`, and `.cif` files in the upload cell.
4. Run ingestion and indexing.
5. Launch the Gradio app or ask questions directly in notebook cells.

The default path avoids model downloads where possible. Turn on sentence-transformers, reranking, or local LLM generation only when your Colab runtime has enough RAM/GPU.

## Local Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python app.py
```

Then open the local Gradio URL printed by the app.

## Optional Integrations

The code is local-first. These services can be added later without changing the data model:

- Qdrant Cloud or local Qdrant for durable vector search.
- Supabase for hosted metadata, auth, or datasets.
- Groq for hosted inference.
- LangSmith for tracing.
- Hugging Face gated/private models via `HUGGINGFACE_TOKEN`.
- Materials Project via `MATERIALS_PROJECT_API_KEY`.

Keep secrets in `.env`; never put real keys in source files or notebooks.

## Project Layout

```text
app.py
app/
rag/
parsers/
evaluators/
notebooks/
tests/
sample_data/
data/raw/
data/processed/
data/index/
data/evals/
```

## Retrieval Design

The retrieval pipeline classifies the query, expands chemistry terms and formulas, combines dense-style semantic search with BM25 keyword matching, applies file-type filters, expands through the relationship graph, reranks candidates, and packs citation-preserving context.

By default, `HybridIndex` uses TF-IDF cosine similarity plus BM25 so it runs without large downloads. In Colab you can enable:

- `BAAI/bge-small-en-v1.5` or `BAAI/bge-m3` embeddings.
- `BAAI/bge-reranker-base` cross-encoder reranking.
- `Qwen/Qwen2.5-3B-Instruct` local Hugging Face generation.

## Evaluation And Feedback

The evaluation tab records:

- semantic overlap
- factual token coverage
- citation correctness
- missing facts
- potential hallucinated facts
- retrieval quality

Records are saved to `data/evals/eval_results.jsonl`. User corrections are saved to `data/evals/corrections.jsonl` and can be exported to:

- `data/evals/sft_dataset.jsonl`
- `data/evals/retrieval_dataset.jsonl`
- `data/evals/preference_dataset.jsonl`

## Notes

Some heavy features are intentionally optional for first-version reliability in Colab. PDF table extraction, RDKit descriptors, pymatgen symmetry analysis, reranking, and local LLM generation all degrade gracefully when dependencies or runtime resources are unavailable.
