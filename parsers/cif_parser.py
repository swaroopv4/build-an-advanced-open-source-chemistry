from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rag.schemas import Chunk, ParsedFile, SourceRef
from rag.utils import file_id_for_path, stable_hash


class CIFParser:
    def parse(self, path: str | Path) -> ParsedFile:
        p = Path(path)
        file_id = file_id_for_path(p)
        parsed = self._parse_with_pymatgen(p) or self._parse_fallback(p)
        summary = (
            f"CIF crystal structure {p.name} has formula {parsed.get('formula') or 'unknown'}, "
            f"space group {parsed.get('space_group') or 'unknown'}, "
            f"cell volume {parsed.get('cell_volume') or 'unknown'}, and "
            f"{len(parsed.get('sites', []))} parsed sites."
        )
        chunk = Chunk(
            chunk_id=stable_hash(f"{file_id}:cif_summary"),
            file_id=file_id,
            file_name=p.name,
            file_type="cif",
            content_type="cif_summary",
            text=summary,
            metadata={
                "formula": parsed.get("formula"),
                "space_group": parsed.get("space_group"),
                "cell_volume": parsed.get("cell_volume"),
                "density": parsed.get("density"),
            },
            source=SourceRef(file_id=file_id, file_name=p.name, file_type="cif", content_type="cif_summary"),
        )
        return ParsedFile(
            file_id=file_id,
            file_name=p.name,
            file_type="cif",
            doc_type="crystal_structure",
            metadata={
                "formula": parsed.get("formula"),
                "space_group": parsed.get("space_group"),
                "lattice": parsed.get("lattice", {}),
                "cell_volume": parsed.get("cell_volume"),
                "density": parsed.get("density"),
            },
            content={**parsed, "structure_summary": summary},
            chunks=[chunk],
        )

    def _parse_with_pymatgen(self, path: Path) -> dict[str, Any] | None:
        try:
            from pymatgen.core import Structure
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

            structure = Structure.from_file(str(path))
            analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
            lattice = structure.lattice
            return {
                "formula": structure.composition.reduced_formula,
                "space_group": analyzer.get_space_group_symbol(),
                "lattice": {
                    "a": lattice.a,
                    "b": lattice.b,
                    "c": lattice.c,
                    "alpha": lattice.alpha,
                    "beta": lattice.beta,
                    "gamma": lattice.gamma,
                },
                "sites": [
                    {
                        "species": site.species_string,
                        "frac_coords": list(map(float, site.frac_coords)),
                    }
                    for site in structure.sites
                ],
                "symmetry": {"number": analyzer.get_space_group_number()},
                "cell_volume": float(lattice.volume),
                "density": float(structure.density),
            }
        except Exception:
            return None

    def _parse_fallback(self, path: Path) -> dict[str, Any]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        fields = self._fields(text)
        lattice = {
            "a": self._float(fields.get("_cell_length_a")),
            "b": self._float(fields.get("_cell_length_b")),
            "c": self._float(fields.get("_cell_length_c")),
            "alpha": self._float(fields.get("_cell_angle_alpha")),
            "beta": self._float(fields.get("_cell_angle_beta")),
            "gamma": self._float(fields.get("_cell_angle_gamma")),
        }
        sites = self._parse_atom_sites(text)
        formula = fields.get("_chemical_formula_sum", "").strip("'\"").replace(" ", "")
        if not formula and sites:
            counts = Counter(site["species"] for site in sites)
            formula = "".join(f"{el}{'' if n == 1 else n}" for el, n in sorted(counts.items()))
        return {
            "formula": formula,
            "space_group": fields.get("_space_group_name_H-M_alt") or fields.get("_symmetry_space_group_name_H-M"),
            "lattice": lattice,
            "sites": sites,
            "symmetry": {},
            "cell_volume": self._cell_volume(lattice),
            "density": self._float(fields.get("_exptl_crystal_density_diffrn")),
        }

    def _fields(self, text: str) -> dict[str, str]:
        fields = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("_"):
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    fields[parts[0]] = parts[1].strip()
        return fields

    def _parse_atom_sites(self, text: str) -> list[dict[str, Any]]:
        lines = text.splitlines()
        sites = []
        headers: list[str] = []
        in_atom_loop = False
        for line in lines:
            stripped = line.strip()
            if stripped == "loop_":
                headers = []
                in_atom_loop = False
                continue
            if stripped.startswith("_atom_site_"):
                headers.append(stripped)
                in_atom_loop = True
                continue
            if in_atom_loop and stripped and not stripped.startswith("_") and not stripped.startswith("#"):
                parts = stripped.split()
                if len(parts) < len(headers):
                    continue
                row = dict(zip(headers, parts))
                species = row.get("_atom_site_type_symbol") or re.sub(r"\d+", "", row.get("_atom_site_label", ""))
                sites.append(
                    {
                        "label": row.get("_atom_site_label"),
                        "species": species,
                        "frac_coords": [
                            self._float(row.get("_atom_site_fract_x")),
                            self._float(row.get("_atom_site_fract_y")),
                            self._float(row.get("_atom_site_fract_z")),
                        ],
                    }
                )
        return sites

    def _float(self, value: str | None) -> float | None:
        if value is None:
            return None
        try:
            return float(re.sub(r"\(.*\)", "", value).strip("'\""))
        except ValueError:
            return None

    def _cell_volume(self, lattice: dict[str, float | None]) -> float | None:
        a, b, c = lattice.get("a"), lattice.get("b"), lattice.get("c")
        alpha, beta, gamma = lattice.get("alpha"), lattice.get("beta"), lattice.get("gamma")
        if None in {a, b, c, alpha, beta, gamma}:
            return None
        ar, br, gr = map(math.radians, [alpha, beta, gamma])
        volume = a * b * c * math.sqrt(
            1 - math.cos(ar) ** 2 - math.cos(br) ** 2 - math.cos(gr) ** 2 + 2 * math.cos(ar) * math.cos(br) * math.cos(gr)
        )
        return round(volume, 4)
