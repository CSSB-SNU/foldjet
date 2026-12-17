"""A minimal macromolecular structure: chains, residues, atoms, bonds, and its mmCIF.

Rows of each table are numpy columns. Atoms carry a key that bonds refer to (keys
survive filtering and reordering); residues and atoms point at their parent row
by index. Residues without atoms are kept (unresolved), and a chain without atoms
is dropped together with its residues.
"""

from __future__ import annotations

import collections
import dataclasses
import importlib.metadata
from typing import TYPE_CHECKING

import numpy as np

from foldjet.data.constants import residue_names
from foldjet.data.featurise import cif
from foldjet.data.featurise.ccd import ChemCompEntry, chem_comp_table

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

PROTEIN_CHAIN = "polypeptide(L)"
RNA_CHAIN = "polyribonucleotide"
DNA_CHAIN = "polydeoxyribonucleotide"
DNA_RNA_HYBRID_CHAIN = "polydeoxyribonucleotide/polyribonucleotide hybrid"
OTHER_CHAIN = "other"
NON_POLYMER_CHAIN = "non-polymer"
BRANCHED_CHAIN = "branched"
WATER = "water"
COVALENT_BOND = "covale"

PEPTIDE_CHAIN_TYPES = frozenset(
    {"cyclic-pseudo-peptide", "polypeptide(D)", PROTEIN_CHAIN, "peptide nucleic acid"}
)
NUCLEIC_ACID_CHAIN_TYPES = frozenset({RNA_CHAIN, DNA_CHAIN, DNA_RNA_HYBRID_CHAIN})
POLYMER_CHAIN_TYPES = frozenset(
    {*NUCLEIC_ACID_CHAIN_TYPES, *PEPTIDE_CHAIN_TYPES, OTHER_CHAIN}
)
LIGAND_CHAIN_TYPES = frozenset({BRANCHED_CHAIN, "macrolide", NON_POLYMER_CHAIN})
NON_POLYMER_CHAIN_TYPES = frozenset({*LIGAND_CHAIN_TYPES, WATER})

# residues written as ATOM records in a polymer chain
STANDARD_POLYMER_TYPES = frozenset(
    residue_names.PROTEIN_TYPES + residue_names.NUCLEIC_TYPES
)

# the _software record of every written mmCIF
# ("unknown" in a source tree without an installed distribution)
try:
    SOFTWARE_VERSION = importlib.metadata.version("foldjet")
except importlib.metadata.PackageNotFoundError:
    SOFTWARE_VERSION = "unknown"
SOFTWARE_NAME = "FoldJet"


def int_id_to_str_id(num: int) -> str:
    """1 -> A, 26 -> Z, 27 -> AA, 28 -> BA (reverse spreadsheet order)."""
    if num <= 0:
        message = f"Only positive integers allowed, got {num}."
        raise ValueError(message)
    num -= 1
    out = []
    while num >= 0:
        out.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(out)


def str_id_to_int_id(str_id: str) -> int:
    """Invert ``int_id_to_str_id`` (upper-case letters only)."""
    if not str_id or not all("A" <= c <= "Z" for c in str_id):
        message = f"String ID must be upper case letters, got {str_id}."
        raise ValueError(message)
    return sum((ord(c) - ord("A") + 1) * 26**i for i, c in enumerate(str_id))


def _objects(values: Sequence | np.ndarray) -> np.ndarray:
    return np.array(values, dtype=object).reshape(-1)


@dataclasses.dataclass(frozen=True)
class Structure:
    """Chains, residues (``res_chain``: chain row), atoms (``atom_res``: residue)."""

    name: str
    chain_id: np.ndarray
    chain_type: np.ndarray
    chain_auth_asym_id: np.ndarray
    chain_entity_id: np.ndarray
    chain_entity_desc: np.ndarray
    res_chain: np.ndarray
    res_id: np.ndarray
    res_name: np.ndarray
    res_auth_seq_id: np.ndarray
    res_insertion_code: np.ndarray
    atom_key: np.ndarray
    atom_res: np.ndarray
    atom_name: np.ndarray
    atom_element: np.ndarray
    atom_x: np.ndarray
    atom_y: np.ndarray
    atom_z: np.ndarray
    atom_b_factor: np.ndarray
    atom_occupancy: np.ndarray
    bond_from: np.ndarray
    bond_dest: np.ndarray
    bond_type: np.ndarray
    bond_role: np.ndarray
    chem_comp: Mapping[str, ChemCompEntry]

    # per-atom views ------------------------------------------------------------
    @property
    def atom_chain(self) -> np.ndarray:
        """The chain row of every atom."""
        return self.res_chain[self.atom_res]

    @property
    def atom_chain_id(self) -> np.ndarray:
        """The chain id of every atom."""
        return self.chain_id[self.atom_chain]

    @property
    def atom_chain_type(self) -> np.ndarray:
        """The chain type of every atom."""
        return self.chain_type[self.atom_chain]

    @property
    def atom_res_id(self) -> np.ndarray:
        """The residue id of every atom."""
        return self.res_id[self.atom_res]

    @property
    def atom_res_name(self) -> np.ndarray:
        """The residue name of every atom."""
        return self.res_name[self.atom_res]

    @property
    def num_atoms(self) -> int:
        """The number of atoms."""
        return len(self.atom_key)

    def bond_atom_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """Atom rows of the from / dest atom of every bond."""
        row = {int(k): i for i, k in enumerate(self.atom_key)}
        return (
            np.array([row[int(k)] for k in self.bond_from], dtype=np.int64),
            np.array([row[int(k)] for k in self.bond_dest], dtype=np.int64),
        )

    # edits ---------------------------------------------------------------------
    def keep_bonds(self, mask: np.ndarray) -> Structure:
        """Return only the bonds where ``mask`` is set."""
        return dataclasses.replace(
            self,
            bond_from=self.bond_from[mask],
            bond_dest=self.bond_dest[mask],
            bond_type=self.bond_type[mask],
            bond_role=self.bond_role[mask],
        )

    def filter_atoms(self, keep: np.ndarray) -> Structure:
        """Return only the atoms where ``keep`` is set; empty chains are dropped."""
        keep = np.asarray(keep, dtype=bool)
        atom_res = self.atom_res[keep]
        kept_chains = np.isin(np.arange(len(self.chain_id)), self.res_chain[atom_res])
        kept_res = kept_chains[self.res_chain]
        chain_map = np.cumsum(kept_chains) - 1
        res_map = np.cumsum(kept_res) - 1
        atom_key = self.atom_key[keep]
        present = set(atom_key.tolist())
        bond_mask = np.array(
            [
                int(a) in present and int(b) in present
                for a, b in zip(self.bond_from, self.bond_dest, strict=True)
            ],
            dtype=bool,
        ).reshape(-1)
        return dataclasses.replace(
            self.keep_bonds(bond_mask),
            chain_id=self.chain_id[kept_chains],
            chain_type=self.chain_type[kept_chains],
            chain_auth_asym_id=self.chain_auth_asym_id[kept_chains],
            chain_entity_id=self.chain_entity_id[kept_chains],
            chain_entity_desc=self.chain_entity_desc[kept_chains],
            res_chain=chain_map[self.res_chain[kept_res]],
            res_id=self.res_id[kept_res],
            res_name=self.res_name[kept_res],
            res_auth_seq_id=self.res_auth_seq_id[kept_res],
            res_insertion_code=self.res_insertion_code[kept_res],
            atom_key=atom_key,
            atom_res=res_map[atom_res],
            atom_name=self.atom_name[keep],
            atom_element=self.atom_element[keep],
            atom_x=self.atom_x[..., keep],
            atom_y=self.atom_y[..., keep],
            atom_z=self.atom_z[..., keep],
            atom_b_factor=self.atom_b_factor[..., keep],
            atom_occupancy=self.atom_occupancy[..., keep],
        )

    def reorder_chains(self, order: Sequence[int]) -> Structure:
        """Return the chains in the given order; residues and atoms follow (stably)."""
        order = np.asarray(order, dtype=np.int64)
        position = np.empty_like(order)
        position[order] = np.arange(len(order))
        res_order = np.argsort(position[self.res_chain], kind="stable")
        res_position = np.empty_like(res_order)
        res_position[res_order] = np.arange(len(res_order))
        atom_order = np.argsort(position[self.res_chain[self.atom_res]], kind="stable")
        return dataclasses.replace(
            self,
            chain_id=self.chain_id[order],
            chain_type=self.chain_type[order],
            chain_auth_asym_id=self.chain_auth_asym_id[order],
            chain_entity_id=self.chain_entity_id[order],
            chain_entity_desc=self.chain_entity_desc[order],
            res_chain=position[self.res_chain[res_order]],
            res_id=self.res_id[res_order],
            res_name=self.res_name[res_order],
            res_auth_seq_id=self.res_auth_seq_id[res_order],
            res_insertion_code=self.res_insertion_code[res_order],
            atom_key=self.atom_key[atom_order],
            atom_res=res_position[self.atom_res[atom_order]],
            atom_name=self.atom_name[atom_order],
            atom_element=self.atom_element[atom_order],
            atom_x=self.atom_x[..., atom_order],
            atom_y=self.atom_y[..., atom_order],
            atom_z=self.atom_z[..., atom_order],
            atom_b_factor=self.atom_b_factor[..., atom_order],
            atom_occupancy=self.atom_occupancy[..., atom_order],
        )

    def with_atoms(
        self,
        *,
        atom_x: np.ndarray,
        atom_y: np.ndarray,
        atom_z: np.ndarray,
        atom_b_factor: np.ndarray,
        atom_occupancy: np.ndarray,
    ) -> Structure:
        """Return a copy with new coordinates, B-factors and occupancies (float32)."""
        f32 = np.float32
        return dataclasses.replace(
            self,
            atom_x=np.asarray(atom_x, f32),
            atom_y=np.asarray(atom_y, f32),
            atom_z=np.asarray(atom_z, f32),
            atom_b_factor=np.asarray(atom_b_factor, f32),
            atom_occupancy=np.asarray(atom_occupancy, f32),
        )

    def add_bonds(
        self,
        pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]],
        bond_type: str,
    ) -> Structure:
        """Return a copy with bonds between atoms named (chain, residue id, atom)."""
        lookup = {
            (c, int(r), a): int(k)
            for c, r, a, k in zip(
                self.atom_chain_id,
                self.atom_res_id,
                self.atom_name,
                self.atom_key,
                strict=True,
            )
        }
        from_key = [lookup[(a[0], int(a[1]), a[2])] for a, _ in pairs]
        dest_key = [lookup[(b[0], int(b[1]), b[2])] for _, b in pairs]
        n = len(pairs)
        return dataclasses.replace(
            self,
            bond_from=np.concatenate(
                [self.bond_from, np.array(from_key, dtype=np.int64)]
            ),
            bond_dest=np.concatenate(
                [self.bond_dest, np.array(dest_key, dtype=np.int64)]
            ),
            bond_type=np.concatenate(
                [self.bond_type, np.full(n, bond_type, dtype=object)]
            ),
            bond_role=np.concatenate([self.bond_role, np.full(n, "?", dtype=object)]),
        )

    # mmCIF -----------------------------------------------------------------------
    def to_mmcif_dict(self, coords_decimal_places: int = 3) -> dict[str, list[str]]:
        """Return the flat mmCIF mapping of this structure."""
        out: dict[str, list[str]] = collections.defaultdict(list)
        out["data_"] = [self.name.replace(" ", "-")]
        out["_entry.id"] = [self.name]
        if self.chem_comp:
            out.update(chem_comp_table(self.chem_comp))
        out["_software.pdbx_ordinal"] = ["1"]
        out["_software.name"] = [SOFTWARE_NAME]
        out["_software.version"] = [SOFTWARE_VERSION]
        out["_software.classification"] = ["other"]
        self._sequence_tables(out)
        self._atom_tables(out, coords_decimal_places)
        return dict(out)

    def to_mmcif(self, coords_decimal_places: int = 3) -> str:
        """Return the mmCIF text of this structure."""
        return cif.write(self.to_mmcif_dict(coords_decimal_places))

    def _sequence_tables(self, out: dict[str, list[str]]) -> None:  # noqa: C901 - 4 tables
        present = set(self.atom_res.tolist())
        by_entity: dict[str, list[int]] = {}
        poly_seq_written: set[str] = set()
        for c in range(len(self.chain_id)):
            chain_id, auth = str(self.chain_id[c]), str(self.chain_auth_asym_id[c])
            entity = str(self.chain_entity_id[c])
            by_entity.setdefault(entity, []).append(c)
            out["_struct_asym.id"].append(chain_id)
            out["_struct_asym.entity_id"].append(entity)
            rows = np.flatnonzero(self.res_chain == c)
            kind = self.chain_type[c]
            polymer = kind in POLYMER_CHAIN_TYPES
            branched = len(rows) > 1 and not polymer and kind != WATER
            write_poly_seq = entity not in poly_seq_written
            for r in rows:
                res_name, res_id = str(self.res_name[r]), str(self.res_id[r])
                seq_num = str(self.res_auth_seq_id[r])
                ins = (self.res_insertion_code[r] or ".").replace("?", ".")
                auth_num = "?" if r not in present else seq_num
                if polymer:
                    for key, value in (
                        ("asym_id", chain_id),
                        ("entity_id", entity),
                        ("seq_id", res_id),
                        ("mon_id", res_name),
                        ("pdb_seq_num", seq_num),
                        ("auth_seq_num", auth_num),
                        ("pdb_strand_id", auth),
                        ("pdb_ins_code", ins),
                        ("hetero", "n"),
                    ):
                        out[f"_pdbx_poly_seq_scheme.{key}"].append(value)
                    if write_poly_seq:
                        out["_entity_poly_seq.entity_id"].append(entity)
                        out["_entity_poly_seq.num"].append(res_id)
                        out["_entity_poly_seq.mon_id"].append(res_name)
                        out["_entity_poly_seq.hetero"].append("n")
                        poly_seq_written.add(entity)
                elif branched:
                    for key, value in (
                        ("asym_id", chain_id),
                        ("entity_id", entity),
                        ("mon_id", res_name),
                        ("num", res_id),
                        ("pdb_asym_id", auth),
                        ("pdb_seq_num", seq_num),
                        ("auth_asym_id", auth),
                        ("auth_seq_num", auth_num),
                        ("pdb_ins_code", ins),
                        ("hetero", "n"),
                    ):
                        out[f"_pdbx_branch_scheme.{key}"].append(value)
                else:
                    for key, value in (
                        ("asym_id", chain_id),
                        ("entity_id", entity),
                        ("mon_id", res_name),
                        ("pdb_seq_num", seq_num),
                        ("auth_seq_num", auth_num),
                        ("pdb_strand_id", auth),
                        ("pdb_ins_code", ins),
                    ):
                        out[f"_pdbx_nonpoly_scheme.{key}"].append(value)
        for entity, chains in by_entity.items():
            first = chains[0]
            out["_entity.id"].append(entity)
            out["_entity.pdbx_description"].append(str(self.chain_entity_desc[first]))
            kind = str(self.chain_type[first])
            if kind not in POLYMER_CHAIN_TYPES:
                out["_entity.type"].append(kind)
            else:
                out["_entity.type"].append("polymer")
                out["_entity_poly.entity_id"].append(entity)
                out["_entity_poly.type"].append(kind)
                out["_entity_poly.pdbx_strand_id"].append(
                    ",".join(str(self.chain_auth_asym_id[c]) for c in chains)
                )

    def _atom_tables(self, out: dict[str, list[str]], places: int) -> None:
        n_models = 1 if self.atom_x.ndim == 1 else int(np.prod(self.atom_x.shape[:-1]))
        total = self.num_atoms * n_models
        out["_atom_site.id"] = [str(i) for i in range(1, total + 1)]
        out["_atom_site.label_alt_id"] = ["."] * total
        out["_atom_site.Cartn_x"] = format_floats(self.atom_x.ravel(), places)
        out["_atom_site.Cartn_y"] = format_floats(self.atom_y.ravel(), places)
        out["_atom_site.Cartn_z"] = format_floats(self.atom_z.ravel(), places)
        b = self.atom_b_factor
        out["_atom_site.B_iso_or_equiv"] = format_floats(
            np.tile(b, n_models) if b.ndim == 1 else b.ravel(), 2
        )
        o = self.atom_occupancy
        out["_atom_site.occupancy"] = format_floats(
            np.tile(o, n_models) if o.ndim == 1 else o.ravel(), 2
        )
        chain = self.atom_chain
        comp = self.res_name[self.atom_res]
        asym = self.chain_id[chain]
        entity = self.chain_entity_id[chain]
        seq = self.res_id.astype(str).astype(object)[self.atom_res]
        non_polymer = ~np.isin(self.chain_type[chain], list(POLYMER_CHAIN_TYPES))
        seq[non_polymer] = "."
        auth_asym = self.chain_auth_asym_id[chain]
        auth_seq = self.res_auth_seq_id[self.atom_res]
        ins = np.array(
            ["?" if v is None else v for v in self.res_insertion_code[self.atom_res]],
            dtype=object,
        )
        group = np.array(
            [
                "ATOM" if (not het and c in STANDARD_POLYMER_TYPES) else "HETATM"
                for c, het in zip(comp, non_polymer, strict=True)
            ],
            dtype=object,
        )

        def tile(values: np.ndarray) -> list[str]:
            return (
                values.tolist() if n_models == 1 else np.tile(values, n_models).tolist()
            )

        out["_atom_site.group_PDB"] = tile(group)
        out["_atom_site.label_atom_id"] = tile(self.atom_name)
        out["_atom_site.type_symbol"] = tile(self.atom_element)
        out["_atom_site.label_comp_id"] = tile(comp)
        out["_atom_site.label_asym_id"] = tile(asym)
        out["_atom_site.label_entity_id"] = tile(entity)
        out["_atom_site.label_seq_id"] = tile(seq)
        out["_atom_site.auth_asym_id"] = tile(auth_asym)
        out["_atom_site.auth_seq_id"] = tile(auth_seq)
        out["_atom_site.auth_comp_id"] = tile(comp)
        out["_atom_site.auth_atom_id"] = tile(self.atom_name)
        out["_atom_site.pdbx_PDB_ins_code"] = tile(ins)
        out["_atom_site.pdbx_PDB_model_num"] = [
            str(m + 1) for m in range(n_models) for _ in range(self.num_atoms)
        ]
        if len(self.bond_from):
            self._bond_tables(out, asym, seq, comp, auth_asym, auth_seq, ins)

    def _bond_tables(self, out: dict[str, list[str]], *columns: np.ndarray) -> None:
        asym, seq, comp, auth_asym, auth_seq, ins = columns
        p1, p2 = self.bond_atom_indices()
        n = len(p1)
        for side, idx in (("1", p1), ("2", p2)):
            out[f"_struct_conn.ptnr{side}_label_asym_id"] = asym[idx].tolist()
            out[f"_struct_conn.ptnr{side}_label_comp_id"] = comp[idx].tolist()
            out[f"_struct_conn.ptnr{side}_label_seq_id"] = seq[idx].tolist()
            out[f"_struct_conn.ptnr{side}_label_atom_id"] = self.atom_name[idx].tolist()
            out[f"_struct_conn.ptnr{side}_auth_asym_id"] = auth_asym[idx].tolist()
            out[f"_struct_conn.ptnr{side}_auth_seq_id"] = auth_seq[idx].tolist()
            out[f"_struct_conn.pdbx_ptnr{side}_PDB_ins_code"] = ins[idx].tolist()
            out[f"_struct_conn.pdbx_ptnr{side}_label_alt_id"] = ["?"] * n
            out[f"_struct_conn.ptnr{side}_symmetry"] = ["1_555"] * n
        out["_struct_conn.pdbx_value_order"] = ["?"] * n
        counts: collections.Counter = collections.Counter()
        for kind, role in zip(self.bond_type, self.bond_role, strict=True):
            counts[kind] += 1
            out["_struct_conn.id"].append(f"{kind}{counts[kind]}")
            out["_struct_conn.pdbx_role"].append(role)
            out["_struct_conn.conn_type_id"].append(kind)
        kinds = sorted(set(self.bond_type.tolist()))
        out["_struct_conn_type.id"] = kinds
        out["_struct_conn_type.criteria"] = ["?"] * len(kinds)
        out["_struct_conn_type.reference"] = ["?"] * len(kinds)


def format_floats(values: np.ndarray, places: int) -> list[str]:
    """Fixed-point text of float32 values (``%.{places}f``)."""
    return [
        f"{v:.{places}f}"
        for v in np.asarray(values, dtype=np.float32).astype(np.float64).tolist()
    ]


def from_atoms(
    *,
    name: str,
    chain_id: np.ndarray,
    chain_type: np.ndarray,
    res_id: np.ndarray,
    res_name: np.ndarray,
    atom_name: np.ndarray,
    atom_element: np.ndarray,
    all_residues: Mapping[str, Sequence[tuple[str, int]]],
    chem_comp: Mapping[str, ChemCompEntry] | None = None,
) -> Structure:
    """Build a structure from per-atom columns (contiguous chains), all residues.

    Every chain is its own entity (entity id = chain position + 1); author ids equal
    the label ids; coordinates are zero, occupancies one.
    """
    n = len(res_id)
    if n == 0:
        message = "A structure needs at least one atom."
        raise ValueError(message)
    starts = np.concatenate(([0], np.flatnonzero(chain_id[1:] != chain_id[:-1]) + 1))
    ids = chain_id[starts]
    if len(set(chain_id.tolist())) != len(starts):
        message = f"Chain IDs must be contiguous, but got {chain_id}"
        raise ValueError(message)
    if set(all_residues) != set(ids.tolist()):
        message = "all_residues must name exactly the chains of the atoms"
        raise ValueError(message)
    chain_row = {c: i for i, c in enumerate(ids.tolist())}
    order = [(c, rn, int(ri)) for c in ids.tolist() for rn, ri in all_residues[c]]
    res_row = {r: i for i, r in enumerate(order)}
    res_ids = np.array([r for _, _, r in order], dtype=np.int32)
    atom_res = np.array(
        [
            res_row[(c, rn, int(ri))]
            for c, rn, ri in zip(chain_id, res_name, res_id, strict=True)
        ]
    )
    zeros = np.zeros(n, dtype=np.float32)
    return Structure(
        name=name,
        chain_id=_objects(ids),
        chain_type=_objects(chain_type[starts]),
        chain_auth_asym_id=_objects(ids),
        chain_entity_id=_objects([str(i + 1) for i in range(len(ids))]),
        chain_entity_desc=_objects(["."] * len(ids)),
        res_chain=np.array([chain_row[c] for c, _, _ in order], dtype=np.int64),
        res_id=res_ids,
        res_name=_objects([rn for _, rn, _ in order]),
        res_auth_seq_id=res_ids.astype(str).astype(object),
        res_insertion_code=_objects(["?"] * len(order)),
        atom_key=np.arange(n, dtype=np.int64),
        atom_res=atom_res.astype(np.int64),
        atom_name=_objects(atom_name),
        atom_element=_objects(atom_element),
        atom_x=zeros,
        atom_y=zeros.copy(),
        atom_z=zeros.copy(),
        atom_b_factor=zeros.copy(),
        atom_occupancy=np.ones(n, dtype=np.float32),
        bond_from=np.empty(0, dtype=np.int64),
        bond_dest=np.empty(0, dtype=np.int64),
        bond_type=np.empty(0, dtype=object),
        bond_role=np.empty(0, dtype=object),
        chem_comp=dict(chem_comp or {}),
    )
