"""Reading side of the gemmi emulation: ``make_structure_from_block``, ``read_structure`` and the ``Structure``
operations BoltzGen's parsers call (merge_chain_parts, transform_to_assembly, remove_*, setup_entities).

Each behaviour here was matched against gemmi 0.7.5 on real files (see ``~/fj-io-bench/bg/struct_cmp.py``).
"""

from __future__ import annotations

import re

import numpy as np

from foldjet.data.structure import bg_cif
from foldjet.data.structure.bg_gemmi import (
    Asu,
    Atom,
    AtomAddress,
    AtomCols,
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

    def __init__(
        self, name: str, mat: np.ndarray, vec: np.ndarray, type_: str = ""
    ) -> None:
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
        out = [[*prev, n] for prev in out for n in names]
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
    mats = [
        [_col(block, f"_pdbx_struct_oper_list.matrix[{i}][{j}]") for j in (1, 2, 3)]
        for i in (1, 2, 3)
    ]
    vecs = [_col(block, f"_pdbx_struct_oper_list.vector[{i}]") for i in (1, 2, 3)]
    for k, name in enumerate(oid):
        m = np.array([[float(mats[i][j][k]) for j in range(3)] for i in range(3)])
        v = np.array([float(vecs[i][k]) for i in range(3)])
        opers[bg_cif.unquote(name)] = Operator(
            bg_cif.unquote(name), m, v, _nullable(otype[k]) if k < len(otype) else ""
        )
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
                raise NotImplementedInCompat(
                    "gemmi assembly operator products ((1-2)(3-4)) are not implemented"
                )
        asm.generators.append(g)
    return order


# ------------------------------------------------------------------------------------ structure from block
def make_structure_from_block(block) -> Structure:
    """``gemmi.make_structure_from_block`` for an mmCIF block."""
    from foldjet.data.structure import bg_gemmi_pdb

    if isinstance(block, bg_gemmi_pdb.StructureBlock):
        return bg_gemmi_pdb.structure_from_block(block)
    st = Structure()
    st.name = block.name
    if not isinstance(block, bg_cif.NativeBlock):
        raise NotImplementedInCompat(
            "make_structure_from_block: only blocks read from a file"
        )
    native = block._native
    # ---- entities
    ent_id = _col(block, "_entity.id")
    ent_type = _col(block, "_entity.type")
    entities: dict[str, Entity] = {}
    for i, eid in enumerate(ent_id):
        e = Entity(bg_cif.unquote(eid))
        e.entity_type = _ENTITY_TYPES.get(
            bg_cif.unquote(ent_type[i]).lower(), EntityType.Unknown
        )
        entities[e.name] = e
        st.entities.append(e)
    poly_id = _col(block, "_entity_poly.entity_id")
    poly_type = _col(block, "_entity_poly.type")
    for i, eid in enumerate(poly_id):
        e = entities.get(bg_cif.unquote(eid))
        if e is not None and i < len(poly_type):
            e.polymer_type = _POLY_TYPES.get(
                bg_cif.unquote(poly_type[i]).lower(), PolymerType.Unknown
            )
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
    if "atom_site" in native.categories() or any(
        c.lower() == "atom_site" for c in native.categories()
    ):
        _read_atom_site(st, native, entities)
    # ---- connections
    _read_connections(st, block)
    st.assemblies = _read_assemblies(block)
    return st


def _read_atom_site(st: Structure, native, entities: dict[str, Entity]) -> None:
    from foldjet.data.structure.bg_native import intern_spans

    cat = next(c for c in native.categories() if c.lower() == "atom_site")
    items = {x.lower(): x for x in native.items(cat)}
    n = native.nrows(cat)
    address = native._buf.address

    def interned(item: str, default: str):
        """``(ids int32 [n], table np object array)`` of one string column."""
        if item.lower() in items:
            ids, table = intern_spans(address, native.spans(cat, items[item.lower()]))
            return ids, np.array(table, dtype=object)
        return np.zeros(n, np.int32), np.array([default], dtype=object)

    def first_of(*names: str, default: str):
        for nm in names:
            if nm.lower() in items:
                return interned(nm, default)
        return interned("", default)

    g_ids, g_tbl = interned("group_PDB", "ATOM")
    e_ids, e_tbl = interned("type_symbol", "")
    n_ids, n_tbl = first_of("label_atom_id", "auth_atom_id", default="")
    a_ids, a_tbl = interned("label_alt_id", ".")
    c_ids, c_tbl = first_of("label_comp_id", "auth_comp_id", default="")
    s_ids, s_tbl = interned("label_asym_id", "")
    t_ids, t_tbl = interned("label_entity_id", "")
    i_ids, i_tbl = interned("pdbx_PDB_ins_code", "?")
    ch_ids, ch_tbl = first_of("auth_asym_id", "label_asym_id", default="")
    m_ids, m_tbl = interned("pdbx_PDB_model_num", "1")
    null_int = -(2**31)
    label_seq = (
        native.ints(cat, items["label_seq_id"], null=null_int)
        if "label_seq_id" in items
        else np.full(n, null_int, np.int32)
    )
    auth_seq = (
        native.ints(cat, items["auth_seq_id"], null=null_int)
        if "auth_seq_id" in items
        else label_seq
    )
    serial = native.ints(cat, items["id"]) if "id" in items else np.zeros(n, np.int32)
    xs = (
        native.floats(cat, items["cartn_x"]) + 0.0
    ).tolist()  # gemmi reads "-0.000" as +0.0
    ys = (native.floats(cat, items["cartn_y"]) + 0.0).tolist()
    zs = (native.floats(cat, items["cartn_z"]) + 0.0).tolist()
    occ = (
        (native.floats(cat, items["occupancy"]) + 0.0).astype(np.float32).tolist()
        if "occupancy" in items
        else [1.0] * n
    )
    bf = (
        (native.floats(cat, items["b_iso_or_equiv"]) + 0.0).astype(np.float32).tolist()
        if "b_iso_or_equiv" in items
        else [0.0] * n
    )
    if "pdbx_formal_charge" in items:
        charge = native.ints(cat, items["pdbx_formal_charge"], null=0).tolist()
    else:
        charge = [0] * n

    ent_type = {k: e.entity_type for k, e in entities.items()}
    _populate(
        st,
        ent_type,
        n,
        g_ids,
        g_tbl,
        e_ids,
        e_tbl,
        n_ids,
        n_tbl,
        a_ids,
        a_tbl,
        c_ids,
        c_tbl,
        s_ids,
        s_tbl,
        t_ids,
        t_tbl,
        i_ids,
        i_tbl,
        ch_ids,
        ch_tbl,
        m_ids,
        m_tbl,
        null_int,
        label_seq,
        auth_seq,
        serial,
        xs,
        ys,
        zs,
        occ,
        bf,
        charge,
    )


def _populate(
    st,
    ent_type,
    n,
    g_ids,
    g_tbl,
    e_ids,
    e_tbl,
    n_ids,
    n_tbl,
    a_ids,
    a_tbl,
    c_ids,
    c_tbl,
    s_ids,
    s_tbl,
    t_ids,
    t_tbl,
    i_ids,
    i_tbl,
    ch_ids,
    ch_tbl,
    m_ids,
    m_tbl,
    null_int,
    label_seq,
    auth_seq,
    serial,
    xs,
    ys,
    zs,
    occ,
    bf,
    charge,
) -> None:
    """Chains, residues and (lazy) atoms from per-atom columns: ids into string tables plus numeric lists."""
    # per-atom Python values, one numpy take each
    elem_objs = np.array([Element(s) for s in e_tbl.tolist()], dtype=object)
    elements = elem_objs[e_ids].tolist()
    names = n_tbl[n_ids].tolist()
    altlocs = np.array(
        ["\0" if s in (".", "?") else s for s in a_tbl.tolist()], dtype=object
    )[a_ids].tolist()
    het = g_tbl[g_ids] == "HETATM"
    serial_l = serial.tolist()
    auth_l = auth_seq.tolist()
    label_l = label_seq.tolist()

    # boundaries of models, chains (auth chain name changes) and residues
    if n == 0:
        return
    new_model = np.concatenate(([True], m_ids[1:] != m_ids[:-1]))
    new_chain = new_model | np.concatenate(([True], ch_ids[1:] != ch_ids[:-1]))
    new_res = new_chain | np.concatenate(
        (
            [True],
            (auth_seq[1:] != auth_seq[:-1])
            | (i_ids[1:] != i_ids[:-1])
            | (c_ids[1:] != c_ids[:-1])
            | (s_ids[1:] != s_ids[:-1]),
        )
    )
    starts = np.flatnonzero(new_res).tolist()
    ends = [*starts[1:], n]
    chain_first = new_chain[starts].tolist()
    model_first = new_model[starts].tolist()
    icode_l = np.array(
        [" " if s in ("?", ".") else s for s in i_tbl.tolist()], dtype=object
    )[i_ids[starts]].tolist()
    c_names = c_tbl[c_ids[starts]].tolist()
    sub_names = s_tbl[s_ids[starts]].tolist()
    ent_ids = t_tbl[t_ids[starts]].tolist()
    chain_names = ch_tbl[ch_ids[starts]].tolist()
    model_names = m_tbl[m_ids[starts]].tolist()
    cols = AtomCols()
    cols.names, cols.altlocs, cols.elements = names, altlocs, elements
    cols.xs, cols.ys, cols.zs, cols.occ, cols.bf, cols.charge, cols.serial = (
        xs,
        ys,
        zs,
        occ,
        bf,
        charge,
        serial_l,
    )
    is_h = np.array([Element(s).atomic_number == 1 for s in e_tbl.tolist()], bool)[
        e_ids
    ]
    cols.h_prefix = np.concatenate(([0], np.cumsum(is_h))).tolist()
    has_alt = np.array([s not in (".", "?") for s in a_tbl.tolist()], bool)[a_ids]
    cols.alt_prefix = np.concatenate(([0], np.cumsum(has_alt))).tolist()
    model = None
    chain = None
    for k, (s, e) in enumerate(zip(starts, ends, strict=True)):
        if model_first[k]:
            mn = model_names[k]
            model = Model(int(mn) if mn.lstrip("-").isdigit() else 1)
            st.models.append(model)
        if chain_first[k]:
            chain = Chain(chain_names[k])
            model.chains.append(chain)
        res = Residue()
        res.name = c_names[k]
        res.seqid = SeqId(None if auth_l[s] == null_int else auth_l[s], icode_l[k])
        res.label_seq = None if label_l[s] == null_int else label_l[s]
        res.subchain = sub_names[k]
        res.entity_id = ent_ids[k]
        res.het_flag = "H" if het[s] else "A"
        res.entity_type = ent_type.get(ent_ids[k], EntityType.Unknown)
        res._atoms = None
        res._src = (cols, s, e)
        chain.residues.append(res)


def _read_connections(st: Structure, block) -> None:
    ids = _col(block, "_struct_conn.id")
    if not ids:
        return
    types = _col(block, "_struct_conn.conn_type_id")

    def cols(p: str):
        return (
            _col(block, f"_struct_conn.ptnr{p}_auth_asym_id")
            or _col(block, f"_struct_conn.ptnr{p}_label_asym_id"),
            _col(block, f"_struct_conn.ptnr{p}_auth_seq_id")
            or _col(block, f"_struct_conn.ptnr{p}_label_seq_id"),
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
        con.type = _CONN_TYPES.get(
            bg_cif.unquote(types[i]).lower(), ConnectionType.Unknown
        )
        for partner, cc in ((con.partner1, c1), (con.partner2, c2)):
            chain, seq, ins, comp, atom, altloc, _sym = cc
            partner.chain_name = bg_cif.unquote(chain[i]) if chain else ""
            num = seq[i] if seq else "?"
            icode = _nullable(ins[i]) if ins else ""
            partner.res_id.seqid = SeqId(
                int(num) if num not in ("?", ".") else None, icode or " "
            )
            partner.res_id.name = bg_cif.unquote(comp[i]) if comp else ""
            partner.atom_name = bg_cif.unquote(atom[i]) if atom else ""
            av = _nullable(altloc[i]) if altloc else ""
            partner.altloc = av[0] if av else "\0"
        s1 = c1[6][i] if c1[6] else "1_555"
        s2 = c2[6][i] if c2[6] else "1_555"
        con.asu = (
            Asu.Same
            if s1 in ("1_555", "?", ".") and s2 in ("1_555", "?", ".")
            else Asu.Different
        )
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
            ch.residues = [
                r for r in ch.residues if not find_tabulated_residue(r.name).is_water()
            ]


def remove_hydrogens(self: Structure) -> None:
    for model in self.models:
        for ch in model.chains:
            for r in ch.residues:
                if r._atoms is None:
                    c, s, e = r._src
                    if c.h_prefix[e] == c.h_prefix[s]:
                        continue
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
                if (
                    r._atoms is None
                    and r._src[0].alt_prefix[r._src[2]]
                    == r._src[0].alt_prefix[r._src[1]]
                ):
                    kept.append(r)
                    i = j
                    continue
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
    raise NotImplementedInCompat(
        f"transform_to_assembly: naming {how} (BoltzGen uses AddNumber)"
    )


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
            if (a.pos.x - b.pos.x) ** 2 + (a.pos.y - b.pos.y) ** 2 + (
                a.pos.z - b.pos.z
            ) ** 2 < tol2:
                hit = b
                break
        if hit is None:
            kept.append(a)
            continue
        k = counts.get(id(hit), 1)
        hit.pos = Position(
            (hit.pos.x * k + a.pos.x) / (k + 1),
            (hit.pos.y * k + a.pos.y) / (k + 1),
            (hit.pos.z * k + a.pos.z) / (k + 1),
        )
        hit.occ = float(np.float32(min(1.0, float(np.float32(hit.occ + a.occ)))))
        counts[id(hit)] = k + 1
    c.atoms = kept


def _select(gen: Generator, model: Model) -> list[tuple[str, list[Residue]]]:
    partial: list[tuple[str, list[Residue]]] = []
    for ch in model.chains:
        if ch.name in gen.chains:
            partial.append((ch.name, list(ch.residues)))
        elif gen.subchains:
            rs = [r for r in ch.residues if r.subchain in gen.subchains]
            if rs:
                partial.append((ch.name, rs))
    return partial


def _adopt_residue(r: Residue, oper: Operator, suffix: str) -> Residue:
    """The only copy of ``r`` that the assembly makes: reuse the object (the source model is dropped afterwards)."""
    r.subchain = r.subchain + suffix
    if not oper.transform.is_identity():
        m = oper.transform.mat.tolist()
        v = oper.transform.vec.tolist()
        if r._atoms is None and r._xf is None:
            r._xf = (m, v)
            return r
        for a in r.atoms:
            p = a.pos
            a.pos = Position._make(
                m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + v[0],
                m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + v[1],
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + v[2],
            )
    return r


def _lazy_copy(r: Residue, oper: Operator, suffix: str) -> Residue:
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
    out._atoms = None
    out._src = r._src
    if not oper.transform.is_identity():
        out._xf = (oper.transform.mat.tolist(), oper.transform.vec.tolist())
    return out


def _slow_residues(gen: Generator, partial) -> set[int]:
    """Ids of source residues whose copies must go through the atom-level path: not lazy, or two images of an atom
    lie within the special-position tolerance (checked on whole columns).
    """
    ops = gen.operators
    slow: set[int] = set()
    lazy = []
    for _, rs in partial:
        for r in rs:
            if r._atoms is None and r._xf is None:
                lazy.append(r)
            else:
                slow.add(id(r))
    if len(ops) < 2 or not lazy:
        return slow
    cols = lazy[0]._src[0]
    if any(r._src[0] is not cols for r in lazy):
        return slow | {id(r) for r in lazy}
    idx = np.concatenate([np.arange(r._src[1], r._src[2]) for r in lazy])
    if len(idx) * len(ops) * (len(ops) - 1) // 2 > 4e7:
        return slow | {id(r) for r in lazy}
    rid = np.repeat(np.arange(len(lazy)), [r._src[2] - r._src[1] for r in lazy])
    pts = cols.xyz()[idx]
    images = [
        pts @ np.asarray(o.transform.mat).T + np.asarray(o.transform.vec) for o in ops
    ]
    tol2 = SPECIAL_POSITION_TOL * SPECIAL_POSITION_TOL
    hit = np.zeros(len(lazy), bool)
    for a in range(len(ops)):
        for b in range(a + 1, len(ops)):
            near = ((images[a] - images[b]) ** 2).sum(axis=1) < tol2 * 1.0001
            if near.any():
                hit[np.unique(rid[near])] = True
    return slow | {id(lazy[i]) for i in np.flatnonzero(hit)}


def make_assembly(
    assembly: Assembly, model: Model, how
) -> tuple[Model, list[tuple[set[str], int]], set[str]]:
    new_model = Model(model.num)
    copies: list[tuple[set[str], int]] = []
    created: set[str] = set()
    placed: dict = {}
    counts: dict = {}
    n = 0
    total = sum(len(g.operators) for g in assembly.generators)
    uses: dict[int, int] = {}
    for gen in assembly.generators:
        for _, rs in _select(gen, model):
            for r in rs:
                uses[id(r)] = uses.get(id(r), 0) + len(gen.operators)
    for gen in assembly.generators:
        partial = _select(gen, model)
        slow = _slow_residues(gen, partial) if len(gen.operators) > 1 else set()
        for oper in gen.operators:
            n += 1
            copies.append(({c for c, _ in partial}, n))
            fresh: list[tuple[tuple, Atom]] = []
            for cname, rs in partial:
                ch = Chain(_name_copy(how, cname, n))
                for ri, r in enumerate(rs):
                    if uses[id(r)] == 1:
                        c = _adopt_residue(r, oper, str(n))
                    elif uses[id(r)] == len(gen.operators) and id(r) not in slow:
                        c = _lazy_copy(r, oper, str(n))
                        created.add(c.subchain)
                        ch.residues.append(c)
                        continue
                    else:
                        c = _copy_residue(r, oper, str(n))
                    created.add(c.subchain)
                    key = (cname, ri)
                    if n > 1:
                        _merge_special(c, key, placed, counts)
                        if not c.atoms:
                            continue
                    ch.residues.append(c)
                    if total > 1:
                        fresh.extend((key, a) for a in c.atoms)
                new_model.chains.append(ch)
            for key, a in fresh:
                placed.setdefault((*key, a.name), []).append(a)
    serial = 0
    for ch in new_model.chains:
        for r in ch.residues:
            if r._atoms is None:
                r._serial_base = serial + 1
                serial += len(r)
                continue
            for a in r.atoms:
                serial += 1
                a.serial = serial
    return new_model, copies, created


def transform_to_assembly(
    self: Structure, assembly_name: str, how=HowToNameCopiedChain.Short, logger=None
) -> None:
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
        e.subchains = [
            f"{s}{k}"
            for s in e.subchains
            for k in range(1, nmax + 1)
            if f"{s}{k}" in present
        ]
    # connections: every copy gets the connections whose two partner chains were both put in it
    new_conns = []
    exists = {
        (ch.name, r.seqid.num, r.seqid.icode, r.name)
        for ch in (self.models[0].chains if self.models else [])
        for r in ch.residues
    }
    for c in conns:
        if c.asu == Asu.Different:
            continue
        for names, n in copies:
            if (
                c.partner1.chain_name in names
                and c.partner2.chain_name in names
                and all(
                    (
                        _name_copy(how, p.chain_name, n),
                        p.res_id.seqid.num,
                        p.res_id.seqid.icode,
                        p.res_id.name,
                    )
                    in exists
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
    if low.endswith((".pdb", ".ent", ".pdb.gz")):
        from foldjet.data.structure import bg_gemmi_pdb

        return bg_gemmi_pdb.read_structure_pdb(p)
    raise NotImplementedInCompat(
        f"gemmi.read_structure({p!r}): only mmCIF and PDB files"
    )


from foldjet.data.structure.bg_gemmi_pdb import (
    make_mmcif_block,
    setup_entities,
)

Structure.setup_entities = setup_entities
_orig_block = Structure.make_mmcif_block


def _block(self, groups=None):
    if hasattr(self, "_pdb"):
        return make_mmcif_block(self)
    return _orig_block(self, groups)


Structure.make_mmcif_block = _block


_unused = (ResidueSpan, AtomAddress)
