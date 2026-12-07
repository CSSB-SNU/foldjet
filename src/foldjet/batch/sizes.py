"""Token / heavy-atom counts of a batch's inputs, before any featurisation: the scheduler's bucket and cost key.

The count follows the AF3 tokenisation every FoldJet model uses: a standard polymer residue is one token; a modified residue in a polymer,
a ligand and a glycan are one token per heavy atom. Heavy atoms come from the CCD database the input uses (a SMILES ligand: RDKit).
A wrong count only moves a target to another bucket of the scheduler (its graphs are captured for the bucket the featuriser selects
anyway); it never changes a result.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from foldjet.data.inputs.fasta import _AA_1TO3

_PROTEIN = dict(_AA_1TO3)
_RNA = {"A": "A", "C": "C", "G": "G", "U": "U", "N": "N"}
_DNA = {"A": "DA", "C": "DC", "G": "DG", "T": "DT", "N": "DN"}
#: residues counted as one token (MSE is read as MET, as AF3 does)
_STANDARD = set(_AA_1TO3.values()) | {
    "UNK",
    "A",
    "C",
    "G",
    "U",
    "N",
    "DA",
    "DC",
    "DG",
    "DT",
    "DN",
    "MSE",
}
_DEFAULT_HEAVY = 10  # a component the database does not know


class HeavyAtoms:
    """Heavy atoms per CCD code, read lazily from one CCD database."""

    def __init__(self, ccd_db: Any) -> None:
        self._path = ccd_db
        self._comps: Any = None
        self._cache: dict[str, int] = {}

    def __call__(self, code: str, default: int = _DEFAULT_HEAVY) -> int:
        code = code.upper()
        if code not in self._cache:
            if self._comps is None:
                from foldjet.data.ccd import CCDDatabase  # noqa: PLC0415

                self._comps = CCDDatabase(self._path).chem_comps()
            try:
                symbols = self._comps[code]["_chem_comp_atom.type_symbol"]
                self._cache[code] = sum(
                    1 for s in symbols if s.upper() not in ("H", "D")
                )
            except (KeyError, TypeError):
                self._cache[code] = default
        return self._cache[code]


def _smiles_heavy(smiles: str) -> int:
    try:
        from rdkit import Chem  # noqa: PLC0415

        mol = Chem.MolFromSmiles(smiles)
        return mol.GetNumHeavyAtoms() if mol is not None else _DEFAULT_HEAVY
    except Exception:  # noqa: BLE001 - an estimate only
        return _DEFAULT_HEAVY


def _polymer(codes: list[str], heavy: HeavyAtoms) -> tuple[int, int]:
    tokens = atoms = 0
    last_modified = False
    for code in codes:
        last_modified = False
        if code.upper() in _STANDARD:
            tokens += 1
            atoms += (
                heavy(code, 9) - 1
            )  # the leaving atom (OXT / OP3) is not in a chain
        else:  # a modified residue: one token per heavy atom, leaving atom dropped
            n = heavy(code) - 1
            tokens += n
            atoms += n
            last_modified = True
    if tokens:
        atoms += 1  # the terminal residue keeps its leaving atom
        tokens += last_modified  # ... a token of its own when that residue is tokenised per atom
    return tokens, atoms


def _input_size(target: Any, heavy: HeavyAtoms) -> tuple[int, int]:
    tokens = atoms = 0
    for chain in target.chains:
        if chain.kind == "ligand":
            n = sum(heavy(code) for code in chain.ccds)
            tokens, atoms = tokens + n, atoms + n
        else:
            t, a = _polymer(list(chain.ccds), heavy)
            tokens, atoms = tokens + t, atoms + a
    return tokens, atoms


def _payload_size(payload: Mapping[str, Any], heavy: HeavyAtoms) -> tuple[int, int]:
    tokens = atoms = 0
    for entry in payload.get("sequences", []):
        kind, body = next(iter(entry.items()))
        copies = len(body["id"]) if isinstance(body.get("id"), list) else 1
        if kind == "ligand":
            if body.get("smiles"):
                n = _smiles_heavy(body["smiles"])
            else:
                n = sum(heavy(code) for code in body.get("ccdCodes", []))
            t, a = n, n
        else:
            letters = {"protein": _PROTEIN, "rna": _RNA, "dna": _DNA}[kind]
            codes = [
                letters.get(ch, "UNK" if kind == "protein" else "N")
                for ch in body["sequence"]
            ]
            for mod in body.get("modifications", []):
                code = mod.get("ptmType") or mod.get("modificationType")
                position = mod.get("ptmPosition") or mod.get("basePosition")
                if code and position and 0 < int(position) <= len(codes):
                    codes[int(position) - 1] = code
            t, a = _polymer(codes, heavy)
        tokens, atoms = tokens + copies * t, atoms + copies * a
    return tokens, atoms


def estimate_size(
    inputs: Any, ccd_db: Any = None, heavy: HeavyAtoms | None = None
) -> tuple[int, int]:
    """(tokens, heavy atoms) of a loaded `foldjet.Inputs` (a YAML target or an AF3 JSON payload)."""
    if inputs.target is not None:
        heavy = heavy or HeavyAtoms(inputs.target.spec.ccd_db)
        return _input_size(inputs.target, heavy)
    if heavy is None:
        from foldjet.data.ccd import default_path  # noqa: PLC0415

        heavy = HeavyAtoms(ccd_db or default_path())
    return _payload_size(inputs.payload or {}, heavy)
