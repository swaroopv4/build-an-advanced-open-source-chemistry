from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rag.schemas import Chunk, ParsedFile, SourceRef
from rag.utils import chunk_text, extract_doi, extract_formulas, file_id_for_path, stable_hash


HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z0-9,:\-/ ()]{4,90}$")
CAPTION_RE = re.compile(r"\b(Fig(?:ure)?\.?\s*\d+[:.\s].{20,500})", re.IGNORECASE)


class PDFParser:
    """PDF parser with PyMuPDF/pdfplumber support and a text fallback for tests."""

    def parse(self, path: str | Path) -> ParsedFile:
        p = Path(path)
        file_id = file_id_for_path(p)
        pages = self._extract_pages(p)
        tables = self._extract_tables(p)
        figures = self._extract_figure_captions(pages)
        full_text = "\n".join(page["text"] for page in pages)
        title = self._guess_title(pages, p.name)
        metadata = {
            "title": title,
            "authors": [],
            "chemical_entities": [],
            "formulas": extract_formulas(full_text),
            "doi": extract_doi(full_text),
        }
        chunks = self._build_chunks(file_id, p.name, pages, tables, figures)
        return ParsedFile(
            file_id=file_id,
            file_name=p.name,
            file_type="pdf",
            doc_type="research_paper",
            metadata=metadata,
            content={"pages": pages, "tables": tables, "figures": figures},
            chunks=chunks,
        )

    def _extract_pages(self, path: Path) -> list[dict[str, Any]]:
        try:
            import fitz  # PyMuPDF

            pages = []
            with fitz.open(path) as doc:
                for i, page in enumerate(doc, start=1):
                    text = page.get_text("text") or ""
                    pages.append(
                        {
                            "page_number": i,
                            "text": text,
                            "sections": self._extract_headings(text),
                        }
                    )
            if pages:
                return pages
        except Exception:
            pass

        # Last-resort fallback keeps tests and malformed text-like PDFs usable.
        raw = path.read_bytes().decode("utf-8", errors="ignore")
        return [{"page_number": 1, "text": raw, "sections": self._extract_headings(raw)}]

    def _extract_tables(self, path: Path) -> list[dict[str, Any]]:
        tables: list[dict[str, Any]] = []
        try:
            import pdfplumber

            with pdfplumber.open(path) as pdf:
                for page_index, page in enumerate(pdf.pages, start=1):
                    for table_index, table in enumerate(page.extract_tables() or [], start=1):
                        rows = [["" if cell is None else str(cell) for cell in row] for row in table]
                        markdown = self._table_to_markdown(rows)
                        if markdown:
                            tables.append(
                                {
                                    "page_number": page_index,
                                    "table_index": table_index,
                                    "markdown": markdown,
                                    "rows": rows,
                                }
                            )
        except Exception:
            return tables
        return tables

    def _extract_figure_captions(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        figures = []
        for page in pages:
            for idx, match in enumerate(CAPTION_RE.findall(page.get("text", "")), start=1):
                figures.append(
                    {
                        "page_number": page["page_number"],
                        "figure_index": idx,
                        "caption": re.sub(r"\s+", " ", match).strip(),
                    }
                )
        return figures

    def _extract_headings(self, text: str) -> list[str]:
        headings = []
        for line in (text or "").splitlines():
            line = line.strip()
            if HEADING_RE.match(line) and len(line.split()) <= 12:
                headings.append(line)
        return headings[:20]

    def _guess_title(self, pages: list[dict[str, Any]], fallback: str) -> str:
        first_text = pages[0]["text"] if pages else ""
        for line in first_text.splitlines():
            line = line.strip()
            if 12 <= len(line) <= 180 and not line.lower().startswith(("abstract", "keywords")):
                return line
        return Path(fallback).stem

    def _table_to_markdown(self, rows: list[list[str]]) -> str:
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        padded = [row + [""] * (width - len(row)) for row in rows]
        header = padded[0]
        sep = ["---"] * width
        body = padded[1:]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
        lines += ["| " + " | ".join(row) + " |" for row in body]
        return "\n".join(lines)

    def _build_chunks(
        self,
        file_id: str,
        file_name: str,
        pages: list[dict[str, Any]],
        tables: list[dict[str, Any]],
        figures: list[dict[str, Any]],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            section = page["sections"][0] if page.get("sections") else None
            for idx, text in enumerate(chunk_text(page.get("text", "")), start=1):
                chunk_id = stable_hash(f"{file_id}:page:{page['page_number']}:{idx}:{text[:80]}")
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        file_id=file_id,
                        file_name=file_name,
                        file_type="pdf",
                        content_type="text",
                        text=text,
                        metadata={"page": page["page_number"], "section": section, "paragraph_index": idx},
                        source=SourceRef(
                            file_id=file_id,
                            file_name=file_name,
                            file_type="pdf",
                            page=page["page_number"],
                            section=section,
                            content_type="text",
                        ),
                    )
                )
        for table in tables:
            text = f"Table {table['table_index']} on page {table['page_number']}:\n{table['markdown']}"
            chunks.append(
                Chunk(
                    chunk_id=stable_hash(f"{file_id}:table:{table['page_number']}:{table['table_index']}"),
                    file_id=file_id,
                    file_name=file_name,
                    file_type="pdf",
                    content_type="table",
                    text=text,
                    metadata={"page": table["page_number"], "table_index": table["table_index"]},
                    source=SourceRef(
                        file_id=file_id,
                        file_name=file_name,
                        file_type="pdf",
                        page=table["page_number"],
                        content_type="table",
                    ),
                )
            )
        for fig in figures:
            text = f"Figure {fig['figure_index']} caption on page {fig['page_number']}: {fig['caption']}"
            chunks.append(
                Chunk(
                    chunk_id=stable_hash(f"{file_id}:figure:{fig['page_number']}:{fig['figure_index']}"),
                    file_id=file_id,
                    file_name=file_name,
                    file_type="pdf",
                    content_type="figure_caption",
                    text=text,
                    metadata={"page": fig["page_number"], "figure_index": fig["figure_index"]},
                    source=SourceRef(
                        file_id=file_id,
                        file_name=file_name,
                        file_type="pdf",
                        page=fig["page_number"],
                        content_type="figure_caption",
                    ),
                )
            )
        return chunks
