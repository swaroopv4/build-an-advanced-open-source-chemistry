from pathlib import Path

from parsers.cif_parser import CIFParser
from parsers.mol2_parser import MOL2Parser
from parsers.pdf_parser import PDFParser


def test_pdf_parser_text_fallback(tmp_path: Path) -> None:
    path = tmp_path / "paper_ABC.pdf"
    path.write_text(
        "Advanced ABC Study\nAbstract\nThe material ABC has formula C2H6O. Figure 1: A useful molecular diagram is shown.",
        encoding="utf-8",
    )
    parsed = PDFParser().parse(path)
    assert parsed.file_type == "pdf"
    assert parsed.metadata["title"] == "Advanced ABC Study"
    assert "C2H6O" in parsed.metadata["formulas"]
    assert parsed.chunks


def test_mol2_parser_extracts_atoms_bonds_formula(tmp_path: Path) -> None:
    path = tmp_path / "ethanol.mol2"
    path.write_text(
        """@<TRIPOS>MOLECULE
ethanol
 3 2 0 0 0
SMALL
USER_CHARGES
@<TRIPOS>ATOM
1 C1 0.000 0.000 0.000 C.3 1 ETH 0.000
2 C2 1.500 0.000 0.000 C.3 1 ETH 0.000
3 O1 2.100 1.200 0.000 O.3 1 ETH -0.300
@<TRIPOS>BOND
1 1 2 1
2 2 3 1
""",
        encoding="utf-8",
    )
    parsed = MOL2Parser().parse(path)
    assert parsed.metadata["molecule_name"] == "ethanol"
    assert parsed.metadata["formula"] == "C2O"
    assert parsed.metadata["atom_count"] == 3
    assert parsed.metadata["bond_count"] == 2


def test_cif_parser_extracts_lattice_and_sites(tmp_path: Path) -> None:
    path = tmp_path / "NaCl.cif"
    path.write_text(
        """data_NaCl
_chemical_formula_sum 'Na Cl'
_cell_length_a 5.6402
_cell_length_b 5.6402
_cell_length_c 5.6402
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 Na 0 0 0
Cl1 Cl 0.5 0.5 0.5
""",
        encoding="utf-8",
    )
    parsed = CIFParser().parse(path)
    assert parsed.file_type == "cif"
    assert parsed.metadata["lattice"]["a"] == 5.6402
    assert len(parsed.content["sites"]) == 2
    assert parsed.chunks[0].content_type == "cif_summary"
