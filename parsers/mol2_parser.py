from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from rag.schemas import Chunk, ParsedFile, SourceRef
from rag.utils import file_id_for_path, stable_hash


ATOMIC_WEIGHTS = {
    "H": 1.008,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "Br": 79.904,
    "I": 126.904,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.982,
    "Si": 28.085,
    "K": 39.098,
    "Ca": 40.078,
    "Fe": 55.845,
    "Cu": 63.546,
    "Zn": 65.38,
}


class MOL2Parser:
    def parse(self, path: str | Path) -> ParsedFile:
        p = Path(path)
        file_id = file_id_for_path(p)
        raw = p.read_text(encoding="utf-8", errors="ignore")
        parsed = self._parse_mol2(raw)
        formula = self._formula(parsed["atoms"])
        molecular_weight = round(sum(ATOMIC_WEIGHTS.get(atom["element"], 0.0) for atom in parsed["atoms"]), 4)
        has_3d = any(abs(atom.get(axis, 0.0)) > 1e-8 for atom in parsed["atoms"] for axis in ("z",))
        descriptors = self._rdkit_descriptors(raw)
        descriptors.update(
            {
                "atom_count": len(parsed["atoms"]),
                "bond_count": len(parsed["bonds"]),
                "formal_charge_sum": round(sum(atom.get("charge", 0.0) for atom in parsed["atoms"]), 4),
                "has_2d_coordinates": len(parsed["atoms"]) > 0,
                "has_3d_coordinates": has_3d,
            }
        )
        text_summary = (
            f"MOL2 molecule {parsed['molecule_name']} has formula {formula}, "
            f"molecular weight {molecular_weight}, {len(parsed['atoms'])} atoms, "
            f"{len(parsed['bonds'])} bonds, and {'3D' if has_3d else '2D/flat'} coordinates."
        )
        chunk = Chunk(
            chunk_id=stable_hash(f"{file_id}:mol2_summary"),
            file_id=file_id,
            file_name=p.name,
            file_type="mol2",
            content_type="mol2_summary",
            text=text_summary,
            metadata={"formula": formula, "molecule_name": parsed["molecule_name"], **descriptors},
            source=SourceRef(file_id=file_id, file_name=p.name, file_type="mol2", content_type="mol2_summary"),
        )
        return ParsedFile(
            file_id=file_id,
            file_name=p.name,
            file_type="mol2",
            doc_type="molecular_structure",
            metadata={
                "molecule_name": parsed["molecule_name"],
                "formula": formula,
                "molecular_weight": molecular_weight,
                "atom_count": len(parsed["atoms"]),
                "bond_count": len(parsed["bonds"]),
            },
            content={**parsed, "formula": formula, "molecular_weight": molecular_weight, "descriptors": descriptors, "text_summary": text_summary},
            chunks=[chunk],
        )

    def _parse_mol2(self, raw: str) -> dict[str, Any]:
        lines = raw.splitlines()
        molecule_name = "unknown_molecule"
        atoms: list[dict[str, Any]] = []
        bonds: list[dict[str, Any]] = []
        section = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.upper().startswith("@<TRIPOS>"):
                section = stripped.upper().replace("@<TRIPOS>", "")
                if section == "MOLECULE":
                    for j in range(i + 1, min(i + 4, len(lines))):
                        candidate = lines[j].strip()
                        if candidate and not candidate.startswith("@"):
                            molecule_name = candidate
                            break
                continue
            if not stripped:
                continue
            parts = stripped.split()
            if section == "ATOM" and len(parts) >= 6:
                element = self._element_from_atom(parts[1], parts[5])
                atoms.append(
                    {
                        "atom_id": parts[0],
                        "name": parts[1],
                        "x": float(parts[2]),
                        "y": float(parts[3]),
                        "z": float(parts[4]),
                        "atom_type": parts[5],
                        "element": element,
                        "charge": float(parts[8]) if len(parts) >= 9 and self._is_float(parts[8]) else 0.0,
                    }
                )
            elif section == "BOND" and len(parts) >= 4:
                bonds.append(
                    {
                        "bond_id": parts[0],
                        "origin_atom_id": parts[1],
                        "target_atom_id": parts[2],
                        "bond_type": parts[3],
                    }
                )
        return {"molecule_name": molecule_name, "atoms": atoms, "bonds": bonds, "raw_block": raw}

    def _element_from_atom(self, atom_name: str, atom_type: str) -> str:
        token = atom_type.split(".")[0]
        if token in ATOMIC_WEIGHTS:
            return token
        match = re.match(r"([A-Z][a-z]?)", atom_name)
        return match.group(1) if match else token.capitalize()

    def _formula(self, atoms: list[dict[str, Any]]) -> str:
        counts = Counter(atom["element"] for atom in atoms if atom.get("element"))
        if not counts:
            return ""
        ordered = []
        for element in ["C", "H"]:
            if element in counts:
                ordered.append((element, counts.pop(element)))
        ordered.extend(sorted(counts.items()))
        return "".join(f"{el}{'' if count == 1 else count}" for el, count in ordered)

    def _rdkit_descriptors(self, raw: str) -> dict[str, Any]:
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors

            mol = Chem.MolFromMol2Block(raw, sanitize=True, removeHs=False)
            if mol is None:
                return {}
            return {
                "rdkit_mol_weight": float(Descriptors.MolWt(mol)),
                "logp": float(Descriptors.MolLogP(mol)),
                "tpsa": float(Descriptors.TPSA(mol)),
                "h_bond_donors": int(Descriptors.NumHDonors(mol)),
                "h_bond_acceptors": int(Descriptors.NumHAcceptors(mol)),
            }
        except Exception:
            return {}

    def _is_float(self, value: str) -> bool:
        try:
            float(value)
            return True
        except ValueError:
            return False
