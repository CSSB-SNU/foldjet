"""Reading side of the gemmi emulation: ``make_structure_from_block``, ``read_structure`` and the ``Structure``
operations BoltzGen's parsers call (merge_chain_parts, transform_to_assembly, remove_*, setup_entities).

Each behaviour here was matched against gemmi 0.7.5 on real files (see ``~/fj-io-bench/bg/struct_cmp.py``).
"""

from __future__ import annotations

import re

import numpy as np

from foldjet.structure import bg_cif
from foldjet.structure.bg_gemmi import (
    Asu,
    Atom,
    AtomAddress,
    Chain,
    Connection,
    ConnectionType,
    Element,
    Entity,
    EntityType,
    HowToNameCopiedChain,
    Model,
    NotImplementedInCompat,
    PolymerType,
    Position,
    Residue,
    ResidueSpan,
    SeqId,
    Structure,
    find_tabulated_residue,
)

_ENTITY_TYPES = {
    "polymer": EntityType.Polymer,
    "non-polymer": EntityType.NonPolymer,
    "branched": EntityType.Branched,
    "water": EntityType.Water,
}
_POLY_TYPES = {
    "polypeptide(l)": PolymerType.PeptideL,
    "polypeptide(d)": PolymerType.PeptideD,
    "polydeoxyribonucleotide": PolymerType.Dna,
    "polyribonucleotide": PolymerType.Rna,
    "polydeoxyribonucleotide/polyribonucleotide hybrid": PolymerType.DnaRnaHybrid,
    "polysaccharide(d)": PolymerType.SaccharideD,
    "polysaccharide(l)": PolymerType.SaccharideL,
    "peptide nucleic acid": PolymerType.Pna,
    "cyclic-pseudo-peptide": PolymerType.CyclicPseudoPeptide,
    "other": PolymerType.Other,
}
_CONN_TYPES = {
    "covale": ConnectionType.Covale,
    "disulf": ConnectionType.Disulf,
    "hydrog": ConnectionType.Hydrog,
    "metalc": ConnectionType.MetalC,
}


def _col(block, tag: str):
    """Raw columns of ``tag`` as a list of str (empty list when absent)."""
    return block.find_values(tag)


def _nullable(v: str) -> str:
    return "" if v in (".", "?") else bg_cif.unquote(v)


# ------------------------------------------------------------------------------------ assemblies
class Operator:
    __slots__ = ("name", "transform", "type")

    def __init__(self, name: str, mat: np.ndarray, vec: np.ndarray, type_: str = "") -> None:
        self.name = name
        self.type = type_
        self.transform = _Transform(mat, vec)


class _Transform:
    __slots__ = ("mat", "vec")

    def __init__(self, mat: np.ndarray, vec: np.ndarray) -> None:
        self.mat = mat
        self.vec = vec

    def is_identity(self) -> bool:
        return bool(np.array_equal(self.mat, np.eye(3)) and not self.vec.any())


class Generator:
    def __init__(self) -> None:
        self.chains: list[str] = []
        self.subchains: list[str] = []
        self.operators: list[Operator] = []


class Assembly:
    def __init__(self, name: str) -> None:
        self.name = name
        self.generators: list[Generator] = []
        self.oligomeric_details = ""


def _expand_oper_expression(expr: str) -> list[list[str]]:
    """``(1-60)(61-88)`` / ``1,2`` / ``(1,2)(3)`` -> list of operator-name sequences (cartesian product)."""
    expr = expr.replace(" ", "")
    groups = re.findall(r"\(([^)]*)\)", expr) or [expr]
    lists: list[list[str]] = []
    for g in groups:
        names: list[str] = []
        for part in g.split(","):
            m = re.fullmatch(r"(\d+)-(\d+)", part)
            if m:
                names += [str(i) for i in range(int(m.group(1)), int(m.group(2)) + 1)]
            elif part:
                names.append(part)
        lists.append(names)
    out: list[list[str]] = [[]]
    for names in lists:
        out = [prev + [n] for prev in out for n in names]
    return out


def _read_assemblies(block) -> list[Assembly]:
    ids = _col(block, "_pdbx_struct_assembly.id")
    details = _col(block, "_pdbx_struct_assembly.oligomeric_details")
    asms = {}
    order = []
    for i, a in enumerate(ids):
        asm = Assembly(bg_cif.unquote(a))
        if i < len(details):
            asm.oligomeric_details = _nullable(details[i])
        asms[asm.name] = asm
        order.append(asm)
    opers = {}
    oid = _col(block, "_pdbx_struct_oper_list.id")
    otype = _col(block, "_pdbx_struct_oper_list.type")
    mats = [[_col(block, f"_pdbx_struct_oper_list.matrix[{i}][{j}]") for j in (1, 2, 3)] for i in (1, 2, 3)]
    vecs = [_col(block, f"_pdbx_struct_oper_list.vector[{i}]") for i in (1, 2, 3)]
    for k, name in enumerate(oid):
        m = np.array([[float(mats[i][j][k]) for j in range(3)] for i in range(3)])
        v = np.array([float(vecs[i][k]) for i in range(3)])
        opers[bg_cif.unquote(name)] = Operator(bg_cif.unquote(name), m, v, _nullable(otype[k]) if k < len(otype) else "")
    gen_asm = _col(block, "_pdbx_struct_assembly_gen.assembly_id")
    gen_expr = _col(block, "_pdbx_struct_assembly_gen.oper_expression")
    gen_asym = _col(block, "_pdbx_struct_assembly_gen.asym_id_list")
    for k, aid in enumerate(gen_asm):
        asm = asms.get(bg_cif.unquote(aid))
        if asm is None:
            continue
        g = Generator()
        g.subchains = [s for s in bg_cif.unquote(gen_asym[k]).split(",") if s]
        for seq in _expand_oper_expression(bg_cif.unquote(gen_expr[k])):
            if len(seq) == 1:
                g.operators.append(opers[seq[0]])
            else:
                raise NotImplementedInCompat("gemmi assembly operator products ((1-2)(3-4)) are not implemented")
        asm.generators.append(g)
    return order


# ------------------------------------------------------------------------------------ structure from block
def make_structure_from_block(block) -> Structure:
    """``gemmi.make_structure_from_block`` for an mmCIF block."""
    st = Structure()
    st.name = block.name
    if not isinstance(block, bg_cif.NativeBlock):
        raise NotImplementedInCompat("make_structure_from_block: only blocks read from a file")
    native = block._native
    # ---- entities
    ent_id = _col(block, "_entity.id")
    ent_type = _col(block, "_entity.type")
    entities: dict[str, Entity] = {}
    for i, eid in enumerate(ent_id):
        e = Entity(bg_cif.unquote(eid))
        e.entity_type = _ENTITY_TYPES.get(bg_cif.unquote(ent_type[i]).lower(), EntityType.Unknown)
        entities[e.name] = e
        st.entities.append(e)
    poly_id = _col(block, "_entity_poly.entity_id")
    poly_type = _col(block, "_entity_poly.type")
    for i, eid in enumerate(poly_id):
        e = entities.get(bg_cif.unquote(eid))
        if e is not None and i < len(poly_type):
            e.polymer_type = _POLY_TYPES.get(bg_cif.unquote(poly_type[i]).lower(), PolymerType.Unknown)
    seq_e = _col(block, "_entity_poly_seq.entity_id")
    seq_m = _col(block, "_entity_poly_seq.mon_id")
    for eid, mon in zip(seq_e, seq_m, strict=False):
        e = entities.get(bg_cif.unquote(eid))
        if e is not None:
            e.full_sequence.append(bg_cif.unquote(mon))
    asym_id = _col(block, "_struct_asym.id")
    asym_ent = _col(block, "_struct_asym.entity_id")
    for a, eid in zip(asym_id, asym_ent, strict=False):
        e = entities.get(bg_cif.unquote(eid))
        if e is not None:
            e.subchains.append(bg_cif.unquote(a))
    # ---- atoms
    if "atom_site" in native.categories() or any(c.lower() == "atom_site" for c in native.categories()):
        _read_atom_site(st, native, entities)
    # ---- connections
    _read_connections(st, block)
    st.assemblies = _read_assemblies(block)
    return st


def _read_atom_site(st: Structure, native, entities: dict[str, Entity]) -> None:
    cat = next(c for c in native.categories() if c.lower() == "atom_site")
    items = {x.lower(): x for x in native.items(cat)}

    def strs(item: str, default: str = ""):
        if item.lower() in items:
            return bg_cif.column_strings(native, cat, items[item.lower()])
        return None

    n = native.nrows(cat)
    group = strs("group_PDB") or ["ATOM"] * n
    serial = native.ints(cat, items["id"]) if "id" in items else np.zeros(n, np.int32)
    elem = strs("type_symbol") or [""] * n
    aname = strs("label_atom_id") or strs("auth_atom_id")
    alt = strs("label_alt_id") or ["."] * n
    comp = strs("label_comp_id") or strs("auth_comp_id")
    lasym = strs("label_asym_id") or [""] * n
    lent = strs("label_entity_id") or [""] * n
    lseq = strs("label_seq_id") or ["."] * n
    ins = strs("pdbx_PDB_ins_code") or ["?"] * n
    aseq = strs("auth_seq_id") or lseq
    achain = strs("auth_asym_id") or lasym
    model_num = strs("pdbx_PDB_model_num") or ["1"] * n
    x = (native.floats(cat, items["cartn_x"]) + 0.0).tolist()  # gemmi reads "-0.000" as +0.0
    y = (native.floats(cat, items["cartn_y"]) + 0.0).tolist()
    z = (native.floats(cat, items["cartn_z"]) + 0.0).tolist()
    occ = (native.floats(cat, items["occupancy"]) + 0.0).astype(np.float32).tolist() if "occupancy" in items else [1.0] * n
    bf = (native.floats(cat, items["b_iso_or_equiv"]) + 0.0).astype(np.float32).tolist() if "b_iso_or_equiv" in items else [0.0] * n
    charge = strs("pdbx_formal_charge") or ["?"] * n
    serial = serial.tolist()
    ent_type = {k: e.entity_type for k, e in entities.items()}

    model: Model | None = None
    chain: Chain | None = None
    res: Residue | None = None
    cur_model = None
    elements: dict[str, Element] = {}
    for i in range(n):
        if model is None or model_num[i] != cur_model:
            cur_model = model_num[i]
            model = Model(int(cur_model) if cur_model.lstrip("-").isdigit() else 1)
            st.models.append(model)
            chain = None
            res = None
        cname = achain[i]
        if chain is None or chain.name != cname:
            chain = Chain(cname)
            model.chains.append(chain)
            res = None
        seq_num = int(aseq[i]) if aseq[i] not in (".", "?") else None
        icode = " " if ins[i] in ("?", ".") else ins[i]
        rname = comp[i]
        if (
            res is None
            or res.seqid.num != seq_num
            or res.seqid.icode != icode
            or res.name != rname
            or res.subchain != lasym[i]
        ):
            res = Residue()
            res.name = rname
            res.seqid = SeqId(seq_num, icode)
            res.label_seq = int(lseq[i]) if lseq[i] not in (".", "?") else None
            res.subchain = lasym[i]
            res.entity_id = lent[i]
            res.het_flag = "H" if group[i] == "HETATM" else "A"
            res.entity_type = ent_type.get(lent[i], EntityType.Unknown)
            chain.residues.append(res)
        a = Atom()
        a.name = aname[i]
        a.altloc = "\0" if alt[i] in (".", "?") else alt[i]
        el = elements.get(elem[i])
        if el is None:
            el = elements[elem[i]] = Element(elem[i])
        a.element = el
        a.charge = 0 if charge[i] in ("?", ".") else int(charge[i])
        a.pos = Position(x[i], y[i], z[i])
        a.occ = occ[i]
        a.b_iso = bf[i]
        a.serial = serial[i]
        res.atoms.append(a)


def _read_connections(st: Structure, block) -> None:
    ids = _col(block, "_struct_conn.id")
    if not ids:
        return
    types = _col(block, "_struct_conn.conn_type_id")

    def cols(p: str):
        return (
            _col(block, f"_struct_conn.ptnr{p}_auth_asym_id") or _col(block, f"_struct_conn.ptnr{p}_label_asym_id"),
            _col(block, f"_struct_conn.ptnr{p}_auth_seq_id") or _col(block, f"_struct_conn.ptnr{p}_label_seq_id"),
            _col(block, f"_struct_conn.pdbx_ptnr{p}_PDB_ins_code"),
            _col(block, f"_struct_conn.ptnr{p}_label_comp_id"),
            _col(block, f"_struct_conn.ptnr{p}_label_atom_id"),
            _col(block, f"_struct_conn.pdbx_ptnr{p}_label_alt_id"),
            _col(block, f"_struct_conn.ptnr{p}_symmetry"),
        )

    c1, c2 = cols("1"), cols("2")
    dist = _col(block, "_struct_conn.pdbx_dist_value")
    for i, cid in enumerate(ids):
        con = Connection()
        con.name = bg_cif.unquote(cid)
        con.type = _CONN_TYPES.get(bg_cif.unquote(types[i]).lower(), ConnectionType.Unknown)
        for partner, cc in ((con.partner1, c1), (con.partner2, c2)):
            chain, seq, ins, comp, atom, altloc, _sym = cc
            partner.chain_name = bg_cif.unquote(chain[i]) if chain else ""
            num = seq[i] if seq else "?"
            icode = _nullable(ins[i]) if ins else ""
            partner.res_id.seqid = SeqId(int(num) if num not in ("?", ".") else None, icode or " ")
            partner.res_id.name = bg_cif.unquote(comp[i]) if comp else ""
            partner.atom_name = bg_cif.unquote(atom[i]) if atom else ""
            av = _nullable(altloc[i]) if altloc else ""
            partner.altloc = av[0] if av else "\0"
        s1 = c1[6][i] if c1[6] else "1_555"
        s2 = c2[6][i] if c2[6] else "1_555"
        con.asu = Asu.Same if s1 in ("1_555", "?", ".") and s2 in ("1_555", "?", ".") else Asu.Different
        if dist and dist[i] not in ("?", "."):
            con.reported_distance = float(dist[i])
        st.connections.append(con)


# ------------------------------------------------------------------------------------ operations
def merge_chain_parts(self: Structure, min_sep: int = 0) -> None:
    for model in self.models:
        merged: list[Chain] = []
        by_name: dict[str, Chain] = {}
        for ch in model.chains:
            first = by_name.get(ch.name)
            if first is None:
                by_name[ch.name] = ch
                merged.append(ch)
            else:
                first.residues.extend(ch.residues)
        model.chains = merged


def remove_waters(self: Structure) -> None:
    for model in self.models:
        for ch in model.chains:
            ch.residues = [r for r in ch.residues if not find_tabulated_residue(r.name).is_water()]


def remove_hydrogens(self: Structure) -> None:
    for model in self.models:
        for ch in model.chains:
            for r in ch.residues:
                r.atoms = [a for a in r.atoms if a.element.atomic_number != 1]


def remove_empty_chains(self: Structure) -> None:
    for model in self.models:
        model.chains = [c for c in model.chains if c.residues]


def remove_alternative_conformations(self: Structure) -> None:
    for model in self.models:
        for ch in model.chains:
            kept: list[Residue] = []
            i = 0
            rs = ch.residues
            while i < len(rs):
                j = i + 1
                while j < len(rs) and rs[j].seqid == rs[i].seqid:
                    j += 1
                # microheterogeneity: keep the first residue of a group of equal seqid
                r = rs[i]
                first_alt = None
                out = []
                for a in r.atoms:
                    if a.altloc == "\0":
                        out.append(a)
                    else:
                        if first_alt is None:
                            first_alt = a.altloc
                        if a.altloc == first_alt:
                            a.altloc = "\0"
                            out.append(a)
                r.atoms = out
                kept.append(r)
                i = j
            ch.residues = kept
    # gemmi keeps the altloc code of the first conformer on the atoms


def entity_by_name(self: Structure, name: str):
    for e in self.entities:
        if e.name == name:
            return e
    return None


def _copy_residue(r: Residue, oper: Operator | None, suffix: str) -> Residue:
    out = Residue()
    out.name = r.name
    out.seqid = SeqId(r.seqid.num, r.seqid.icode)
    out.label_seq = r.label_seq
    out.subchain = r.subchain + suffix
    out.entity_id = r.entity_id
    out.entity_type = r.entity_type
    out.het_flag = r.het_flag
    out.segment = r.segment
    out.flag = r.flag
    ident = oper is None or oper.transform.is_identity()
    if not ident:
        m = oper.transform.mat.tolist()
        v = oper.transform.vec.tolist()
    for a in r.atoms:
        b = Atom()
        b.name = a.name
        b.altloc = a.altloc
        b.element = a.element
        b.charge = a.charge
        b.occ = a.occ
        b.b_iso = a.b_iso
        b.serial = a.serial
        p = a.pos
        if ident:
            b.pos = Position(p.x, p.y, p.z)
        else:
            b.pos = Position(
                m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + v[0],
                m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + v[1],
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + v[2],
            )
        out.atoms.append(b)
    return out


def _name_copy(how, orig: str, n: int) -> str:
    if how == HowToNameCopiedChain.AddNumber:
        return orig + str(n)
    raise NotImplementedInCompat(f"transform_to_assembly: naming {how} (BoltzGen uses AddNumber)")


#: An atom whose image under an operator lies within this distance of the same atom of an earlier copy sits on a
#: special position; gemmi folds the copy into the first one (average position, summed occupancy) and drops it.
SPECIAL_POSITION_TOL = 0.5


def _merge_special(c: Residue, key: tuple, placed: dict, counts: dict) -> None:
    """Fold atoms of the copy ``c`` that coincide with earlier images into those images."""
    tol2 = SPECIAL_POSITION_TOL * SPECIAL_POSITION_TOL
    kept = []
    for a in c.atoms:
        hit = None
        for b in placed.get((*key, a.name), ()):
            if (a.pos.x - b.pos.x) ** 2 + (a.pos.y - b.pos.y) ** 2 + (a.pos.z - b.pos.z) ** 2 < tol2:
                hit = b
                break
        if hit is None:
            kept.append(a)
            continue
        k = counts.get(id(hit), 1)
        hit.pos = Position(
            (hit.pos.x * k + a.pos.x) / (k + 1), (hit.pos.y * k + a.pos.y) / (k + 1), (hit.pos.z * k + a.pos.z) / (k + 1)
        )
        hit.occ = float(np.float32(min(1.0, float(np.float32(hit.occ + a.occ)))))
        counts[id(hit)] = k + 1
    c.atoms = kept


def make_assembly(assembly: Assembly, model: Model, how) -> tuple[Model, list[tuple[set[str], int]], set[str]]:
    new_model = Model(model.num)
    copies: list[tuple[set[str], int]] = []
    created: set[str] = set()
    placed: dict = {}
    counts: dict = {}
    n = 0
    for gen in assembly.generators:
        partial: list[tuple[str, list[Residue]]] = []
        for ch in model.chains:
            if ch.name in gen.chains:
                partial.append((ch.name, list(ch.residues)))
            elif gen.subchains:
                rs = [r for r in ch.residues if r.subchain in gen.subchains]
                if rs:
                    partial.append((ch.name, rs))
        for oper in gen.operators:
            n += 1
            copies.append(({c for c, _ in partial}, n))
            fresh: list[tuple[tuple, Atom]] = []
            for cname, rs in partial:
                ch = Chain(_name_copy(how, cname, n))
                for ri, r in enumerate(rs):
                    c = _copy_residue(r, oper, str(n))
                    created.add(c.subchain)
                    key = (cname, ri)
                    if n > 1:
                        _merge_special(c, key, placed, counts)
                        if not c.atoms:
                            continue
                    ch.residues.append(c)
                    fresh.extend((key, a) for a in c.atoms)
                new_model.chains.append(ch)
            for key, a in fresh:
                placed.setdefault((*key, a.name), []).append(a)
    serial = 0
    for ch in new_model.chains:
        for r in ch.residues:
            for a in r.atoms:
                serial += 1
                a.serial = serial
    return new_model, copies, created


def transform_to_assembly(self: Structure, assembly_name: str, how=HowToNameCopiedChain.Short, logger=None) -> None:
    asm = next((a for a in self.assemblies if a.name == assembly_name), None)
    if asm is None:
        raise ValueError(f"no such assembly: {assembly_name}")
    conns = list(self.connections)
    new_models = []
    copies = []
    for model in self.models:
        nm, copies, created = make_assembly(asm, model, how)
        new_models.append(nm)
    self.models = new_models
    # entities: for each former subchain, its copies in operator order
    present = created if self.models else set()
    nmax = copies[-1][1] if copies else 0
    for e in self.entities:
        e.subchains = [f"{s}{k}" for s in e.subchains for k in range(1, nmax + 1) if f"{s}{k}" in present]
    # connections: every copy gets the connections whose two partner chains were both put in it
    new_conns = []
    exists = {(ch.name, r.seqid.num, r.seqid.icode, r.name) for ch in (self.models[0].chains if self.models else []) for r in ch.residues}
    for c in conns:
        if c.asu == Asu.Different:
            continue
        for names, n in copies:
            if (
                c.partner1.chain_name in names
                and c.partner2.chain_name in names
                and all(
                    (_name_copy(how, p.chain_name, n), p.res_id.seqid.num, p.res_id.seqid.icode, p.res_id.name) in exists
                    for p in (c.partner1, c.partner2)
                )
            ):
                d = Connection()
                d.name = c.name
                d.type = c.type
                d.asu = c.asu
                d.reported_distance = c.reported_distance
                for src, dst in ((c.partner1, d.partner1), (c.partner2, d.partner2)):
                    dst.chain_name = _name_copy(how, src.chain_name, n)
                    dst.res_id.seqid = src.res_id.seqid
                    dst.res_id.name = src.res_id.name
                    dst.atom_name = src.atom_name
                    dst.altloc = src.altloc
                new_conns.append(d)
    self.connections = new_conns
    self.assemblies = []


Structure.merge_chain_parts = merge_chain_parts
Structure.remove_waters = remove_waters
Structure.remove_hydrogens = remove_hydrogens
Structure.remove_empty_chains = remove_empty_chains
Structure.remove_alternative_conformations = remove_alternative_conformations
Structure.transform_to_assembly = transform_to_assembly


def read_structure(path, merge_chain_parts: bool = True, format=None) -> Structure:  # noqa: A002
    p = str(path)
    low = p.lower()
    if low.endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz")):
        doc = bg_cif.read(p)
        st = make_structure_from_block(doc[0])
        if merge_chain_parts:
            st.merge_chain_parts()
        return st
    raise NotImplementedInCompat(f"gemmi.read_structure({p!r}): only mmCIF files so far")


def align_sequence_to_polymer(*a, **k):
    raise NotImplementedInCompat("gemmi.align_sequence_to_polymer")


class AlignmentScoring:
    pass


_unused = (ResidueSpan, AtomAddress)
