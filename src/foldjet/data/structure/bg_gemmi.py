"""The ``gemmi`` objects BoltzGen builds and reads, as plain Python classes.

Semantics follow gemmi 0.7.x for the members BoltzGen touches; every implemented name is compared with
the real package in the scratch environment (``~/fj-io-bench/bg``).  Names that BoltzGen does not use are
left out on purpose: a call to one of them raises :class:`NotImplementedInCompat` when it happens.
"""

from __future__ import annotations

import enum
import math
from collections import defaultdict
from typing import ClassVar

import numpy as np

from foldjet.data.structure import bg_cif
from foldjet.data.structure.bg_tables import ELEMENTS, RESIDUE_KINDS, RESINFO


class NotImplementedInCompat(NotImplementedError):
    """A gemmi name that the BoltzGen code paths never call."""


# ----------------------------------------------------------------------------- enums
class EntityType(enum.Enum):
    Unknown = 0
    Polymer = 1
    NonPolymer = 2
    Branched = 3
    Water = 4


class PolymerType(enum.Enum):
    Unknown = 0
    PeptideL = 1
    PeptideD = 2
    Dna = 3
    Rna = 4
    DnaRnaHybrid = 5
    SaccharideD = 6
    SaccharideL = 7
    Pna = 8
    CyclicPseudoPeptide = 9
    Other = 10


class ConnectionType(enum.Enum):
    Unknown = 0
    Covale = 1
    Disulf = 2
    Hydrog = 3
    MetalC = 4


class Asu(enum.Enum):
    Same = 0
    Different = 1
    Any = 2


class ResidueKind(enum.Enum):
    pass


ResidueKind = enum.Enum("ResidueKind", {v: k for k, v in RESIDUE_KINDS.items()})  # type: ignore[misc]  # noqa: F811


class HowToNameCopiedChain(enum.Enum):
    Short = 0
    AddNumber = 1
    Dup = 2


# ----------------------------------------------------------------------------- elements, residue info
_EL = (*ELEMENTS[:119], ("D", 1, 2.0141, "D"))


class Element:
    """``gemmi.Element``: by symbol (any case) or atomic number."""

    __slots__ = ("_i",)
    _BY_NAME: ClassVar[dict[str, int]] = {
        e[3]: i for i, e in enumerate(ELEMENTS[:119])
    } | {"D": 119}
    _RAW: ClassVar[dict[str, int]] = {}

    def __init__(self, arg=0) -> None:
        if isinstance(arg, str):
            i = Element._RAW.get(arg)
            if i is None:
                i = Element._RAW[arg] = Element._BY_NAME.get(arg.strip().upper(), 0)
            self._i = i
        else:
            self._i = int(arg)

    @property
    def name(self) -> str:
        return _EL[self._i][0]
        return _EL[self._i][1]

    @property
    def atomic_number(self) -> int:
        return _EL[self._i][1]

    @property
    def ordinal(self) -> int:
        return self._i

    @property
    def weight(self) -> float:
        return _EL[self._i][2]

    def uname(self) -> str:
        return _EL[self._i][3]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Element) and self._i == other._i

    def __hash__(self) -> int:
        return hash(self._i)

    def __repr__(self) -> str:
        return f"<gemmi.Element {self.name}>"


class ResidueInfo:
    """``gemmi.ResidueInfo`` entries of the tabulated residues."""

    __slots__ = ("hydrogen_count", "kind", "name", "one_letter_code", "weight")

    def __init__(self, name="", kind=0, one="", hcount=0, weight=0.0) -> None:
        self.name = name
        self.kind = ResidueKind(kind)
        self.one_letter_code = one
        self.hydrogen_count = hcount
        self.weight = weight

    def found(self) -> bool:
        return self.kind.value != 0 or self.name != ""

    def is_standard(self) -> bool:
        return self.one_letter_code.isupper()

    def is_water(self) -> bool:
        return self.kind.name == "HOH"

    def is_nucleic_acid(self) -> bool:
        return self.kind.name in ("RNA", "DNA")

    def is_amino_acid(self) -> bool:
        return self.kind.name in ("AA", "AAD", "PAA", "MAA")

    def fasta_code(self) -> str:
        return self.one_letter_code.upper() if self.one_letter_code != " " else "X"


_RESINFO = {r[0]: ResidueInfo(*r) for r in RESINFO}
_NOT_FOUND = ResidueInfo()


def find_tabulated_residue(name: str) -> ResidueInfo:
    return _RESINFO.get(name.upper(), _NOT_FOUND)


# ----------------------------------------------------------------------------- numbers and text
def _fmt_g(v: float, digits: int) -> str:
    """``%.{digits}g`` with exact ties rounded away from zero (gemmi's formatter; glibc rounds ties to even)."""
    s = f"%.{digits}g" % v
    mant = ("%.17e" % v).split("e", 1)[0].replace("-", "").replace(".", "")  # noqa: UP031
    if mant[digits] == "5" and not mant[digits + 1 :].strip(
        "0"
    ):  # a possible tie: decide on the exact value
        from decimal import ROUND_HALF_UP, Decimal

        d = Decimal(v)
        r = d.quantize(
            Decimal(1).scaleb(d.adjusted() - digits + 1), rounding=ROUND_HALF_UP
        )
        return f"%.{digits}g" % float(r)
    return s


def _fmt_double(v: float) -> str:
    return _fmt_g(v, 9)


def _fmt_float32(v: float) -> str:
    """Gemmi writes float members (occupancy, B) with ``%g`` (six significant digits)."""
    return _fmt_g(float(np.float32(v)), 6)


# ----------------------------------------------------------------------------- positions, atoms, residues
class Position:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    @staticmethod
    def _make(x: float, y: float, z: float) -> Position:
        p = Position.__new__(Position)
        p.x = x
        p.y = y
        p.z = z
        return p

    def dist(self, other: Position) -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )


class SeqId:
    """Residue number plus insertion code."""

    __slots__ = ("icode", "num")

    def __init__(self, num=None, icode: str = " ") -> None:
        if isinstance(num, str):
            s = num.strip()
            digits = ""
            i = 0
            if s[:1] in "+-":
                digits, i = s[0], 1
            while i < len(s) and s[i].isdigit():
                digits += s[i]
                i += 1
            self.num = int(digits) if digits else None
            self.icode = s[i] if i < len(s) else " "
        else:
            self.num = num
            self.icode = icode or " "

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, SeqId)
            and self.num == other.num
            and self.icode == other.icode
        )

    def __hash__(self) -> int:
        return hash((self.num, self.icode))

    def __str__(self) -> str:
        return ("" if self.num is None else str(self.num)) + (
            self.icode if self.icode != " " else ""
        )

    def __repr__(self) -> str:
        return f"<gemmi.SeqId {self}>"


class Atom:
    __slots__ = ("altloc", "b_iso", "charge", "element", "name", "occ", "pos", "serial")

    def __init__(self) -> None:
        self.name = ""
        self.altloc = "\0"
        self.charge = 0
        self.occ = 1.0
        self.b_iso = 0.0
        self.serial = 0

    def __getattr__(self, name: str):
        # ``pos`` and ``element`` are almost always assigned by the caller: their defaults are made on demand
        if name == "pos":
            self.pos = Position()
            return self.pos
        if name == "element":
            self.element = Element(0)
            return self.element
        raise AttributeError(name)

    @staticmethod
    def _make(name, altloc, element, pos, occ, b_iso, charge, serial) -> Atom:
        a = Atom.__new__(Atom)
        a.name = name
        a.altloc = altloc
        a.element = element
        a.pos = pos
        a.occ = occ
        a.b_iso = b_iso
        a.charge = charge
        a.serial = serial
        return a

    def has_altloc(self) -> bool:
        return self.altloc != "\0"


class AtomCols:
    """Per-atom columns shared by the residues of one parsed file; residues build their Atom objects on first use."""

    __slots__ = (
        "_xyz",
        "alt_prefix",
        "altlocs",
        "bf",
        "charge",
        "elements",
        "h_prefix",
        "names",
        "occ",
        "serial",
        "xs",
        "ys",
        "zs",
    )

    def xyz(self):
        a = getattr(self, "_xyz", None)
        if a is None:
            a = self._xyz = np.column_stack((self.xs, self.ys, self.zs))
        return a


class Residue:
    __slots__ = (
        "_atoms",
        "_serial_base",
        "_src",
        "_xf",
        "entity_id",
        "entity_type",
        "flag",
        "het_flag",
        "label_seq",
        "name",
        "segment",
        "seqid",
        "subchain",
    )

    def __init__(self) -> None:
        self.name = ""
        self.seqid = SeqId(None, " ")
        self.label_seq = None
        self.subchain = ""
        self.entity_id = ""
        self.entity_type = EntityType.Unknown
        self.het_flag = "\0"
        self.segment = ""
        self.flag = "\0"
        self._atoms: list[Atom] | None = []
        self._src = None
        self._serial_base = None
        self._xf = None

    @property
    def atoms(self) -> list[Atom]:
        a = self._atoms
        if a is None:
            a = self._materialize()
        return a

    @atoms.setter
    def atoms(self, value: list[Atom]) -> None:
        self._atoms = value
        self._src = None

    def _materialize(self) -> list[Atom]:
        c, s, e = self._src
        base = self._serial_base
        P, A = Position._make, Atom._make
        names, alts, els, xs, ys, zs, occ, bf, ch = (
            c.names,
            c.altlocs,
            c.elements,
            c.xs,
            c.ys,
            c.zs,
            c.occ,
            c.bf,
            c.charge,
        )
        xf = self._xf
        if xf is not None:
            m, v = xf
            ser = c.serial
            out = []
            for i in range(s, e):
                x, y, z = xs[i], ys[i], zs[i]
                out.append(
                    A(
                        names[i],
                        alts[i],
                        els[i],
                        P(
                            m[0][0] * x + m[0][1] * y + m[0][2] * z + v[0],
                            m[1][0] * x + m[1][1] * y + m[1][2] * z + v[1],
                            m[2][0] * x + m[2][1] * y + m[2][2] * z + v[2],
                        ),
                        occ[i],
                        bf[i],
                        ch[i],
                        ser[i] if base is None else base + i - s,
                    )
                )
            self._atoms = out
            return out
        if base is None:
            ser = c.serial
            out = [
                A(
                    names[i],
                    alts[i],
                    els[i],
                    P(xs[i], ys[i], zs[i]),
                    occ[i],
                    bf[i],
                    ch[i],
                    ser[i],
                )
                for i in range(s, e)
            ]
        else:
            out = [
                A(
                    names[i],
                    alts[i],
                    els[i],
                    P(xs[i], ys[i], zs[i]),
                    occ[i],
                    bf[i],
                    ch[i],
                    base + i - s,
                )
                for i in range(s, e)
            ]
        self._atoms = out
        return out

    def add_atom(self, atom: Atom, pos: int = -1) -> Atom:
        self.atoms.append(atom)
        return atom

    def __len__(self) -> int:
        if self._atoms is None:
            return self._src[2] - self._src[1]
        return len(self._atoms)

    def __iter__(self):
        return iter(self.atoms)

    def __getitem__(self, i):
        if isinstance(i, str):
            for a in self.atoms:
                if a.name == i:
                    return a
            raise KeyError(i)
        return self.atoms[i]

    def __repr__(self) -> str:
        return f"<gemmi.Residue {self.name}({self.seqid}) with {len(self.atoms)} atoms>"


class ResidueSpan:
    """A view of residues of a chain (a subchain, or all polymer residues)."""

    __slots__ = ("_res",)

    def __init__(self, residues: list[Residue]) -> None:
        self._res = residues

    def __len__(self) -> int:
        return len(self._res)

    def __getitem__(self, i):
        return self._res[i]

    def __iter__(self):
        return iter(self._res)

    def subchain_id(self) -> str:
        return self._res[0].subchain if self._res else ""

    def first_conformer(self):
        return iter(self._res)


class Chain:
    __slots__ = ("name", "residues")

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.residues: list[Residue] = []

    def add_residue(self, residue: Residue, pos: int = -1) -> Residue:
        self.residues.append(residue)
        return residue

    def __len__(self) -> int:
        return len(self.residues)

    def __iter__(self):
        return iter(self.residues)

    def __getitem__(self, i):
        return self.residues[i]

    def get_polymer(self) -> ResidueSpan:
        return ResidueSpan(
            [r for r in self.residues if r.entity_type == EntityType.Polymer]
        )

    def get_ligands(self) -> ResidueSpan:
        return ResidueSpan(
            [r for r in self.residues if r.entity_type == EntityType.NonPolymer]
        )

    def get_waters(self) -> ResidueSpan:
        return ResidueSpan(
            [r for r in self.residues if r.entity_type == EntityType.Water]
        )

    def get_subchain(self, sub: str) -> ResidueSpan:
        return ResidueSpan([r for r in self.residues if r.subchain == sub])

    def subchains(self):
        out: dict[str, list[Residue]] = {}
        for r in self.residues:
            out.setdefault(r.subchain, []).append(r)
        return [ResidueSpan(v) for v in out.values()]


class Model:
    def __init__(self, num: int = 1) -> None:
        self.num = int(num)
        self.chains: list[Chain] = []

    def add_chain(self, chain: Chain, pos: int = -1) -> Chain:
        self.chains.append(chain)
        return chain

    def __len__(self) -> int:
        return len(self.chains)

    def __iter__(self):
        return iter(self.chains)

    def __getitem__(self, i):
        if isinstance(i, str):
            for c in self.chains:
                if c.name == i:
                    return c
            raise KeyError(i)
        return self.chains[i]

    def subchains(self):
        """Residue groups by subchain id, in order of first appearance across chains."""
        out: dict[str, list[Residue]] = {}
        for c in self.chains:
            for r in c.residues:
                out.setdefault(r.subchain, []).append(r)
        return [ResidueSpan(v) for v in out.values()]

    def get_subchain(self, sub: str) -> ResidueSpan:
        return ResidueSpan(
            [r for c in self.chains for r in c.residues if r.subchain == sub]
        )

    def all(self):
        for c in self.chains:
            for r in c.residues:
                for a in r.atoms:
                    yield c, r, a


# ----------------------------------------------------------------------------- entities, connections
class Entity:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self.entity_type = EntityType.Unknown
        self.polymer_type = PolymerType.Unknown
        self.subchains: list[str] = []
        self.full_sequence: list[str] = []
        self.description = ""

    def __repr__(self) -> str:
        return f"<gemmi.Entity {self.name}>"


class ResidueId:
    __slots__ = ("name", "segment", "seqid")

    def __init__(self) -> None:
        self.seqid = SeqId(None, " ")
        self.segment = ""
        self.name = ""


class AtomAddress:
    __slots__ = ("altloc", "atom_name", "chain_name", "res_id")

    def __init__(
        self,
        chain: str = "",
        seqid: SeqId | None = None,
        resname: str = "",
        atom: str = "",
        altloc: str = "\0",
    ) -> None:
        self.chain_name = chain
        self.res_id = ResidueId()
        if seqid is not None:
            self.res_id.seqid = seqid
        self.res_id.name = resname
        self.atom_name = atom
        self.altloc = altloc


class Connection:
    def __init__(self) -> None:
        self.name = ""
        self.type = ConnectionType.Unknown
        self.asu = Asu.Any
        self.partner1 = AtomAddress()
        self.partner2 = AtomAddress()
        self.reported_distance = 0.0


# ----------------------------------------------------------------------------- one-letter codes
def one_letter_code(names) -> str:
    """``gemmi.one_letter_code``: the tabulated letter of a standard residue, ``X`` for anything else."""
    out = []
    for n in names:
        info = find_tabulated_residue(n)
        out.append(info.one_letter_code if info.found() and info.is_standard() else "X")
    return "".join(out)


def pdbx_one_letter_code(names, kind) -> str:
    """``gemmi.pdbx_one_letter_code``: ``_entity_poly.pdbx_seq_one_letter_code`` text."""
    out = []
    for n in names:
        info = find_tabulated_residue(n)
        c = info.one_letter_code
        if info.found() and info.kind == kind and c.isupper():
            out.append(c)
        else:
            out.append(f"({n})")
    return "".join(out)


def sequence_kind(polymer_type: PolymerType) -> ResidueKind:
    return {
        PolymerType.PeptideL: ResidueKind.AA,
        PolymerType.PeptideD: ResidueKind.AAD,
        PolymerType.Dna: ResidueKind.DNA,
        PolymerType.Rna: ResidueKind.RNA,
    }.get(polymer_type, ResidueKind.UNKNOWN)


_POLY_TYPE_TEXT = {
    PolymerType.PeptideL: "polypeptide(L)",
    PolymerType.PeptideD: "polypeptide(D)",
    PolymerType.Dna: "polydeoxyribonucleotide",
    PolymerType.Rna: "polyribonucleotide",
    PolymerType.DnaRnaHybrid: "polydeoxyribonucleotide/polyribonucleotide hybrid",
    PolymerType.Pna: "peptide nucleic acid",
    PolymerType.SaccharideD: "polysaccharide(D)",
    PolymerType.SaccharideL: "polysaccharide(L)",
    PolymerType.CyclicPseudoPeptide: "cyclic-pseudo-peptide",
    PolymerType.Other: "other",
}
_ENTITY_TYPE_TEXT = {
    EntityType.Polymer: "polymer",
    EntityType.NonPolymer: "non-polymer",
    EntityType.Branched: "branched",
    EntityType.Water: "water",
}


class Structure:
    """``gemmi.Structure``: models of chains plus entities, connections and assemblies."""

    def __init__(self) -> None:
        self.name = ""
        self.models: list[Model] = []
        self.entities: list[Entity] = []
        self.connections: list[Connection] = []
        self.assemblies: list = []
        self.spacegroup_hm = ""
        self.cell = (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)
        self.info: dict[str, str] = {}
        self.resolution = 0.0

    # --- model access
    def __len__(self) -> int:
        return len(self.models)

    def __getitem__(self, i):
        return self.models[i]

    def __iter__(self):
        return iter(self.models)

    def add_model(self, model: Model, pos: int = -1) -> Model:
        self.models.append(model)
        return model

    # --- writer
    def make_mmcif_document(self, groups=None):
        doc = bg_cif.Document()
        doc.blocks.append(self.make_mmcif_block(groups))
        return doc

    def make_mmcif_block(self, groups=None):
        block = bg_cif.Block(self.name)
        q = bg_cif.quote
        block.set_pair("_entry.id", q(self.name))
        a, b, c, al, be, ga = self.cell
        block.set_pair("_cell.entry_id", q(self.name))
        for tag, v in zip(
            (
                "length_a",
                "length_b",
                "length_c",
                "angle_alpha",
                "angle_beta",
                "angle_gamma",
            ),
            (a, b, c, al, be, ga),
            strict=True,
        ):
            block.set_pair("_cell." + tag, _fmt_double(v))
        block.set_pair("_symmetry.entry_id", q(self.name))
        block.set_pair("_symmetry.space_group_name_H-M", q(self.spacegroup_hm))
        if self.entities:
            loop = block.init_loop("_entity.", ["id", "type"])
            for e in self.entities:
                loop.add_row([q(e.name), _ENTITY_TYPE_TEXT.get(e.entity_type, "?")])
            polys = [e for e in self.entities if e.entity_type == EntityType.Polymer]
            loop = block.init_loop(
                "_entity_poly.",
                ["entity_id", "type", "pdbx_strand_id", "pdbx_seq_one_letter_code"],
            )
            for e in polys:
                strands = ",".join(e.subchains) if e.subchains else "?"
                seq = (
                    pdbx_one_letter_code(e.full_sequence, sequence_kind(e.polymer_type))
                    if e.full_sequence
                    else "?"
                )
                loop.add_row(
                    [
                        q(e.name),
                        _POLY_TYPE_TEXT.get(e.polymer_type, "?"),
                        strands,
                        seq if seq == "?" else q(seq),
                    ]
                )
            for k in (1, 2):
                block.init_loop(
                    f"_gemmi_unused{k}.", ["x"]
                )  # empty loops: each prints one blank line
        model = self.models[0] if self.models else None
        if model is not None:
            names = sorted({r.name for ch in model.chains for r in ch.residues})
            if names:
                loop = block.init_loop("_chem_comp.", ["id", "type"])
                for n in names:
                    loop.add_row([q(n), "."])
            subs: dict[str, str] = {}
            for ch in model.chains:
                for r in ch.residues:
                    if r.subchain and r.subchain not in subs:
                        subs[r.subchain] = r.entity_id
            if subs:
                loop = block.init_loop("_struct_asym.", ["id", "entity_id"])
                for k, v in subs.items():
                    loop.add_row([q(k), q(v) if v else "?"])
        self._struct_conn(block, model)
        if model is not None:
            els = sorted({a.element.ordinal for _, _, a in model.all()})
            if els:
                loop = block.init_loop("_atom_type.", ["symbol"])
                for o in els:
                    loop.add_row([Element(o).uname()])
        seqs = [
            e
            for e in self.entities
            if e.entity_type == EntityType.Polymer and e.full_sequence
        ]
        loop = block.init_loop(
            "_entity_poly_seq.", ["entity_id", "num", "mon_id", "hetero"]
        )
        for e in seqs:
            for i, n in enumerate(e.full_sequence, 1):
                loop.add_row([q(e.name), str(i), q(n), "?"])
        if model is not None:
            self._atom_site(block)
        return block

    def _struct_conn(self, block, model) -> None:
        if not self.connections:
            block.init_loop("_struct_conn.", ["id"])
            block.init_loop("_struct_conn_type.", ["id"])
            return
        q = bg_cif.quote
        tags = ["id", "conn_type_id"]
        for p in ("1", "2"):
            tags += [
                f"ptnr{p}_label_asym_id",
                f"ptnr{p}_label_comp_id",
                f"ptnr{p}_label_seq_id",
                f"ptnr{p}_label_atom_id",
                f"pdbx_ptnr{p}_label_alt_id",
                f"ptnr{p}_auth_asym_id",
                f"ptnr{p}_auth_seq_id",
                f"pdbx_ptnr{p}_PDB_ins_code",
                f"ptnr{p}_symmetry",
            ]
        tags += ["details", "pdbx_dist_value"]
        loop = block.init_loop("_struct_conn.", tags)
        index: dict[tuple[str, str], list[Residue]] = defaultdict(list)
        if model is not None:
            for ch in model.chains:
                for r in ch.residues:
                    index[(ch.name, str(r.seqid))].append(r)
        types = set()
        for con in self.connections:
            row = [q(con.name), con.type.name.lower()]
            types.add(con.type.name.lower())
            atoms = []
            for p in (con.partner1, con.partner2):
                res = None
                for r in index.get((p.chain_name, str(p.res_id.seqid)), ()):
                    if r.name == p.res_id.name:
                        res = r
                        break
                atom = None
                if res is not None:
                    for at in res.atoms:
                        if at.name == p.atom_name:
                            atom = at
                            break
                atoms.append(atom)
                row += [
                    q(res.subchain) if res is not None and res.subchain else "?",
                    q(p.res_id.name),
                    str(res.label_seq)
                    if res is not None and res.label_seq is not None
                    else "?",
                    q(p.atom_name),
                    "?" if p.altloc == "\0" else q(p.altloc),
                    q(p.chain_name),
                    "?" if p.res_id.seqid.num is None else str(p.res_id.seqid.num),
                    "?" if p.res_id.seqid.icode == " " else q(p.res_id.seqid.icode),
                    "1_555",
                ]
            dist = con.reported_distance
            if (
                not dist
                and atoms[0] is not None
                and atoms[1] is not None
                and con.asu in (Asu.Same, Asu.Any)
            ):
                dist = atoms[0].pos.dist(atoms[1].pos)
            row += ["?", "%.4f" % dist if dist else "?"]  # noqa: UP031
            loop.add_row(row)
        tl = block.init_loop("_struct_conn_type.", ["id"])
        for t in sorted(types):
            tl.add_row([t])

    def _atom_site(self, block) -> None:
        q = bg_cif.quote
        loop = block.init_loop(
            "_atom_site.",
            [
                "group_PDB",
                "id",
                "type_symbol",
                "label_atom_id",
                "label_alt_id",
                "label_comp_id",
                "label_asym_id",
                "label_entity_id",
                "label_seq_id",
                "pdbx_PDB_ins_code",
                "Cartn_x",
                "Cartn_y",
                "Cartn_z",
                "occupancy",
                "B_iso_or_equiv",
                "pdbx_formal_charge",
                "auth_seq_id",
                "auth_asym_id",
                "pdbx_PDB_model_num",
            ],
        )
        from foldjet.data.structure.bg_native import format_atom_site

        ent_type = {e.name: e.entity_type for e in self.entities}  # noqa: F841
        names: list[str] = []
        elems: list[str] = []
        alts: list[str] = []
        charges: list[str] = []
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        occ: list[float] = []
        bfac: list[float] = []
        res_of_atom: list[int] = []
        groups: list[str] = []
        mids: list[str] = []
        tails: list[str] = []
        unames: dict[int, str] = {}
        quoted: dict[str, str] = {}
        std = {}
        nres = 0
        for model in self.models:
            mnum = str(model.num)
            for ch in model.chains:
                cname = q(ch.name)
                for r in ch.residues:
                    het = r.het_flag
                    if het == "\0":
                        std_r = std.get(r.name)
                        if std_r is None:
                            std_r = std[r.name] = find_tabulated_residue(
                                r.name
                            ).is_standard()
                        het = "A" if std_r else "H"
                    groups.append("HETATM" if het == "H" else "ATOM")
                    asym = q(r.subchain) if r.subchain else "?"
                    ent = q(r.entity_id) if r.entity_id else "?"
                    lseq = "." if r.label_seq is None else str(r.label_seq)
                    ins = "?" if r.seqid.icode == " " else q(r.seqid.icode)
                    aseq = "?" if r.seqid.num is None else str(r.seqid.num)
                    mids.append(f"{q(r.name)} {asym} {ent} {lseq} {ins}")
                    tails.append(f"{aseq} {cname} {mnum}")
                    atoms = r.atoms
                    k = len(atoms)
                    res_of_atom.extend([nres] * k)
                    nres += 1
                    for a in atoms:
                        nm = a.name
                        qn = quoted.get(nm)
                        if qn is None:
                            qn = quoted[nm] = q(nm)
                        names.append(qn)
                        el = a.element
                        u = unames.get(id(el))
                        if u is None:
                            u = unames[id(el)] = el.uname()
                        elems.append(u)
                        al = a.altloc
                        alts.append("." if al == "\0" else q(al))
                        c = a.charge
                        charges.append("?" if c == 0 else str(c))
                        p = a.pos
                        xs.append(p.x)
                        ys.append(p.y)
                        zs.append(p.z)
                        occ.append(a.occ)
                        bfac.append(a.b_iso)
        if names:
            occ32 = np.asarray(occ, np.float32).astype(np.float64)
            b32 = np.asarray(bfac, np.float32).astype(np.float64)
            loop.set_raw(
                format_atom_site(
                    (xs, ys, zs),
                    occ32,
                    b32,
                    res_of_atom,
                    names,
                    elems,
                    alts,
                    charges,
                    groups,
                    mids,
                    tails,
                )
            )
