from __future__ import annotations

import shutil
from pathlib import Path

from parsers.cif_parser import CIFParser
from parsers.mol2_parser import MOL2Parser
from parsers.pdf_parser import PDFParser
from rag.schemas import ParsedFile
from rag.utils import detect_file_type, safe_json_dump


class IngestionPipeline:
    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        processed_dir: str | Path = "data/processed",
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.parsers = {
            "pdf": PDFParser(),
            "mol2": MOL2Parser(),
            "cif": CIFParser(),
        }

    def ingest_paths(self, paths: list[str | Path], copy_to_raw: bool = True) -> list[ParsedFile]:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        parsed_files = []
        for source in paths:
            source_path = Path(source)
            target_path = self._copy_to_raw(source_path) if copy_to_raw else source_path
            file_type = detect_file_type(target_path)
            parser = self.parsers.get(file_type)
            if parser is None:
                continue
            parsed = parser.parse(target_path)
            parsed_files.append(parsed)
            safe_json_dump(parsed.model_dump(mode="json"), self.processed_dir / f"{parsed.file_id}.json")
        return parsed_files

    def ingest_directory(self, directory: str | Path, copy_to_raw: bool = True) -> list[ParsedFile]:
        paths = [p for p in Path(directory).iterdir() if p.is_file() and detect_file_type(p) in self.parsers]
        return self.ingest_paths(paths, copy_to_raw=copy_to_raw)

    def _copy_to_raw(self, source_path: Path) -> Path:
        target = self.raw_dir / source_path.name
        if source_path.resolve() != target.resolve():
            shutil.copy2(source_path, target)
        return target
