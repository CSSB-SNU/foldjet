"""Model-independent input loading and validation."""
# ruff: noqa: PLC0415 - native chemistry parsing remains behind explicit loading

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from foldjet.data.inputs.build import Input
from foldjet.errors import InputError


@dataclass(frozen=True, repr=False)
class Inputs:
    """Resolved target resources and their origin, reusable across model families."""

    target: Input | None
    payload: dict[str, Any] | None
    origin: Path

    @property
    def name(self) -> str:
        """Target name independent of model choice."""
        return (
            (self.target.spec.name or "prediction")
            if self.target is not None
            else (self.payload or {}).get("name", "prediction")
        )

    def __repr__(self) -> str:
        chains = (
            len(self.target.chains)
            if self.target is not None
            else len((self.payload or {}).get("sequences", []))
        )
        return (
            f"Inputs(name={self.name!r}, chain_records={chains}, "
            f"origin={str(self.origin)!r})"
        )


def protein(
    sequence: str, *, name: str = "prediction", chain_id: str = "A"
) -> dict[str, Any]:
    """Build a single protein without performing an MSA or template search."""
    if not isinstance(sequence, str):
        message = "Protein sequence must be a string"
        raise InputError(message)
    sequence = "".join(sequence.split()).upper()
    payload = {
        "name": name,
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": chain_id,
                    "sequence": sequence,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }
    return normalize_payload(payload)


#: The AlphaFold Server's own JSON dialect (a list of jobs, whose chains are
#: ``proteinChain`` / ``dnaSequence`` / ``rnaSequence`` / ``ion`` entries with a
#: ``count``), which FoldJet does not read: it takes AlphaFold 3's input format, the
#: ``alphafold3`` dialect. ``ligand`` is left out of the keys on purpose -- AF3's own
#: format uses that name too.
_SERVER_DIALECT = "alphafoldserver"
_SERVER_KEYS = ("proteinChain", "dnaSequence", "rnaSequence", "ion")


def is_server_json(data: Any) -> bool:
    """Whether ``data`` is an AlphaFold Server job file rather than an AF3 input."""
    jobs = data if isinstance(data, list) else [data]
    for job in jobs:
        if not isinstance(job, dict):
            continue
        if str(job.get("dialect", "")).lower() == _SERVER_DIALECT:
            return True
        chains = job.get("sequences")
        if isinstance(chains, list) and any(
            isinstance(c, dict) and any(k in c for k in _SERVER_KEYS) for c in chains
        ):
            return True
    return False


def server_json_error() -> InputError:
    """Return the refusal for a server job file, with what to write instead."""
    message = (
        "This is an AlphaFold Server job file (dialect 'alphafoldserver'), which "
        "FoldJet does not read. It takes AlphaFold 3's own input format (dialect "
        "'alphafold3': one object with `sequences` of `protein` / `dna` / `rna` / "
        "`ligand` entries, each with an `id`), a FASTA file, a FoldJet YAML file "
        "or a bare sequence. The quickest route from a server job is a FASTA: one "
        "`>A|protein` record per chain, with every ligand or ion written again as "
        "its own `>B|ccd` record (a modified residue goes in the sequence as "
        "`(SEP)`; a chain `count` above 1 has no FASTA form and is written out as "
        "that many chains)."
    )
    return InputError(message)


def normalize_payload(data: Any) -> dict[str, Any]:
    """Validate raw AF3 inputs, then supply explicit empty conditioning defaults."""
    if is_server_json(data):
        raise server_json_error()
    if not isinstance(data, dict) or not isinstance(data.get("sequences"), list):
        message = "Inputs must contain an AlphaFold3 sequences list"
        raise InputError(message)
    data.setdefault("name", "prediction")
    data.setdefault("dialect", "alphafold3")
    data.setdefault("version", 1)
    for chain in data["sequences"]:
        if isinstance(chain, dict) and isinstance(chain.get("protein"), dict):
            for key, default in (
                ("unpairedMsa", ""),
                ("pairedMsa", ""),
                ("templates", []),
            ):
                if f"{key}Path" not in chain["protein"]:
                    chain["protein"].setdefault(key, deepcopy(default))
    _validate_structure(data)
    return data


def _validate_structure(data: dict[str, Any]) -> None:
    """Catch model-independent mistakes before weights or CCD features are loaded."""
    name = data.get("name")
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or Path(name).name != name
        or "\\" in name
    ):
        message = "Input name must be a nonempty target name, not a path"
        raise InputError(message)
    if not data["sequences"]:
        message = "Inputs must contain at least one chain"
        raise InputError(message)
    used = set()
    for chain in data["sequences"]:
        _validate_chain(chain, used)


def _validate_chain(chain: Any, used: set[str]) -> None:
    """Validate chain identities and released AF3 polymer/ligand syntax."""
    if (
        not isinstance(chain, dict)
        or len(chain) != 1
        or next(iter(chain)) not in {"protein", "rna", "dna", "ligand"}
    ):
        message = "Each chain must contain exactly one protein, rna, dna or ligand"
        raise InputError(message)
    kind, body = next(iter(chain.items()))
    if not isinstance(body, dict):
        message = "A chain body must be a mapping"
        raise InputError(message)
    ids = body.get("id")
    ids = [ids] if isinstance(ids, str) else ids
    if (
        not isinstance(ids, list)
        or not ids
        or any(
            not isinstance(i, str) or not i or not i.isalpha() or not i.isupper()
            for i in ids
        )
    ):
        message = "Chain ids must be nonempty uppercase alphabetic strings"
        raise InputError(message)
    if any(i in used for i in ids) or len(set(ids)) != len(ids):
        message = "Chain ids must be unique across the target"
        raise InputError(message)
    used.update(ids)
    if kind == "ligand":
        valid = bool(body.get("ccdCodes")) != bool(body.get("smiles"))
    else:
        sequence = body.get("sequence")
        valid = (
            isinstance(sequence, str)
            and bool(sequence)
            and sequence.isalpha()
            and sequence.isascii()
            and sequence.isupper()
        )
    if not valid:
        message = f"Invalid {kind} sequence; ligands require either ccdCodes or smiles"
        raise InputError(message)
    if kind == "ligand":
        check_smiles(ids[0], body.get("smiles"))
    else:
        check_residues(ids[0], kind, body["sequence"])


#: Residue letters FoldJet folds: the 20 amino acids and X (unknown); N for DNA / RNA.
RESIDUES = {
    "protein": "ACDEFGHIKLMNPQRSTVWYX",
    "dna": "ACGTN",
    "rna": "ACGUN",
}


def check_residues(chain: str, kind: str, sequence: str) -> None:
    """Refuse a polymer letter that is no residue of its type (chain, place)."""
    allowed = RESIDUES[kind]
    bad = [(i, c) for i, c in enumerate(sequence.upper(), 1) if c not in allowed]
    if not bad:
        return
    position, letter = bad[0]
    more = f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""
    message = (
        f"Chain {chain}: invalid {kind} residue {letter!r} at position "
        f"{position}{more}. Allowed: {', '.join(allowed)}"
        + (" (X = unknown)" if kind == "protein" else " (N = unknown)")
        + ". Write a modified residue inline as its CCD code, e.g. (SEP)."
    )
    raise InputError(message)


def check_smiles(chain: str, smiles: str | None) -> None:
    """Refuse a SMILES string RDKit cannot read: one line, without RDKit's log."""
    if not smiles:
        return
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        message = (
            f"Chain {chain}: invalid SMILES {smiles!r}. Give one complete SMILES "
            "string, e.g. NC(=N)c1ccccc1 (check brackets and ring closures), "
            "or a CCD code with '>ID|ccd'."
        )
        raise InputError(message)


def read_inputs(
    source: Inputs | Input | Mapping[str, Any] | str | Path, base_dir: str | Path | None
) -> tuple[Input | None, Any, Path]:
    """Read supported source forms without writing intermediate adapter files."""
    from foldjet.data.inputs.build import load

    if isinstance(source, Inputs):
        return source.target, deepcopy(source.payload), source.origin
    origin = Path(base_dir or Path.cwd()).expanduser().resolve() / "input.json"
    if isinstance(source, Input):
        return source, None, origin
    if isinstance(source, Mapping):
        return None, deepcopy(dict(source)), origin
    origin = Path(source).expanduser().resolve()
    if origin.suffix.lower() == ".json":
        return None, json.loads(origin.read_text()), origin
    from foldjet.query import FASTA_SUFFIXES, YAML_SUFFIXES, from_fasta, target_name

    if origin.suffix.lower() in FASTA_SUFFIXES or (
        origin.suffix.lower() not in YAML_SUFFIXES
        and origin.is_file()
        and origin.read_text().lstrip().startswith(">")
    ):
        text = origin.read_text()
        payload = from_fasta(
            text, name=target_name(origin.stem), base_dir=origin.parent
        )
        return None, payload, origin
    return load(origin), None, origin


def load_inputs(
    source: Inputs | Input | Mapping[str, Any] | str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Inputs:
    """Load and validate reusable input resources independently of a model."""
    if isinstance(source, Inputs):
        return source
    target, data, origin = read_inputs(source, base_dir)
    if target is not None:
        chains = tuple(
            replace(chain, a3m_text=target.msa_text(chain))
            if chain.a3m is not None and chain.alignment is None
            else chain
            for chain in target.chains
        )
        return Inputs(
            replace(target, chains=chains)
            if any(a is not b for a, b in zip(chains, target.chains, strict=True))
            else target,
            None,
            origin,
        )
    data = normalize_payload(data)
    from foldjet.data.featurise.query import FoldInput

    try:
        parsed = FoldInput.from_dict(
            {**data, "modelSeeds": data.get("modelSeeds") or [0]}, json_path=origin
        )
    except (ValueError, KeyError, TypeError) as error:
        raise InputError(str(error)) from error
    return Inputs(None, json.loads(parsed.filled().to_json()), origin)


def _ids(body: dict[str, Any]) -> str:
    ids = body.get("id")
    return ", ".join(ids) if isinstance(ids, list) else str(ids)


def check_ccd_codes(known: Any, payload: dict[str, Any]) -> None:
    """Raise `InputError` naming the chain of a CCD code not in ``known``.

    The code may be a ligand, a PTM or a base.

    ``known`` supports ``code in known`` (the CCD lookup). Codes of SMILES ligands
    and plain residues are not looked up.
    """
    for chain in payload.get("sequences", []):
        if not isinstance(chain, dict) or len(chain) != 1:
            continue
        kind, body = next(iter(chain.items()))
        if not isinstance(body, dict):
            continue
        codes = list(body.get("ccdCodes") or [])
        what = "ligand"
        codes.extend(
            mod.get("ptmType") or mod.get("modificationType")
            for mod in body.get("modifications") or []
        )
        if kind != "ligand":
            what = f"{kind} modification"
        for code in codes:
            if isinstance(code, str) and code not in known:
                message = (
                    f"Chain {_ids(body)}: unknown CCD code {code!r} in the {what}. "
                    "Check the spelling (CCD codes are 1-5 letters/digits, e.g. ATP, "
                    "NAG, SEP) or describe a ligand with '>ID|smiles'."
                )
                raise InputError(message)
