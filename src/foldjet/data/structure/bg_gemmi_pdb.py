"""PDB files for the gemmi emulation: ``read_structure`` of a ``.pdb``, ``setup_entities``, sequence alignment and the
block that stands in for ``Structure.make_mmcif_block()`` (BoltzGen only feeds that block back to its own mmCIF parser).

Scope: ATOM / HETATM / TER / MODEL / ENDMDL / SEQRES / LINK / SSBOND / CRYST1 / HEADER / EXPDTA / REMARK 350 (BIOMT)
-- what the PDB entries BoltzGen is given carry.  Anything else on a record BoltzGen's parser would need raises.
Each behaviour is compared with gemmi 0.7.5 (``~/fj-io-bench/bg/pdb_cmp.py``).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from foldjet.data.structure import bg_cif
from foldjet.data.structure.bg_gemmi import (
    Asu,
    Atom,
    Chain,
    Connection,
    ConnectionType,
    Entity,
    EntityType,
    Model,
    PolymerType,
    Position,
    Residue,
    ResidueKind,
    SeqId,
    Structure,
    find_tabulated_residue,
)

_B36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _ligand_suffix(k: int) -> str:
    """The k-th (1-based) ligand subchain of a chain: ``1``..``9``, ``0``, ``01``..``09``, ``0A``..``0Z``, ``10``, ..."""
    if k < 10:
        return str(k)
    if k == 10:
        return "0"
    v = k - 10
    out = ""
    while v:
        out = _B36[v % 36] + out
        v //= 36
    return out.rjust(2, "0")


def _icode(c: str) -> str:
    return " " if c in ("", " ") else c


def _guess_element(name: str) -> str:
    n = name.strip()
    if not n:
        return ""
    if name[0] == " " or len(name) < 4:
        return n.lstrip("0123456789")[:1] if len(n) else ""
    return n.lstrip("0123456789")[:1]


class _Raw:
    """PDB records other than atoms, as the parser needs them."""

    def __init__(self) -> None:
        self.seqres: dict[str, list[str]] = {}
        self.seqres_order: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.header = ""
        self.deposited = ""
        self.expdta: list[str] = []
        self.cryst1: str | None = None
        self.biomt: dict[str, dict[int, list[list[float]]]] = {}
        self.biomt_chains: dict[str, list[str]] = {}
        self.resolution = 0.0


_MONTH = {
    m: i
    for i, m in enumerate(
        [
            "JAN",
            "FEB",
            "MAR",
            "APR",
            "MAY",
            "JUN",
            "JUL",
            "AUG",
            "SEP",
            "OCT",
            "NOV",
            "DEC",
        ],
        1,
    )
}


def _iso_date(s: str) -> str:
    m = re.fullmatch(r"(\d\d)-([A-Z]{3})-(\d\d)", s.strip())
    if not m:
        return ""
    yy = int(m.group(3))
    year = (2000 + yy) if yy < 70 else (1900 + yy)
    return f"{year:04d}-{_MONTH[m.group(2)]:02d}-{int(m.group(1)):02d}"


_REC = re.compile(
    r"^(?:SEQRES|HEADER|EXPDTA|LINK  |SSBOND|CRYST1|REMARK 350).*$", re.MULTILINE
)


def _pdb_columns(data: bytes):
    """ATOM / HETATM columns of every model from the native reader: ``(n, dict of arrays and tables)``."""
    import ctypes as C

    from foldjet.data.structure._lib import lib
    from foldjet.data.structure.bg_native import intern_spans
    from foldjet.data.structure.io import _Buffer, _f64, _i32, _view_spans

    buf = _Buffer(data)
    d = lib()
    handle = d.fj_pdb_read(buf.address, buf.size, 1)
    try:
        n = int(d.fj_pdb_rows(handle))
        sp = [_view_spans(d.fj_pdb_col(handle, i), n) for i in range(16)]
    finally:
        d.fj_free(handle)
    _ = C

    def interned(i):
        ids, table = intern_spans(buf.address, sp[i])
        return ids, np.array(table, dtype=object)

    cols = {"n": n}
    cols["g"] = interned(0)
    cols["name"] = interned(2)
    cols["alt"] = interned(3)
    cols["res"] = interned(4)
    cols["chain"] = interned(5)
    cols["icode"] = interned(7)
    cols["elem"] = interned(13)
    cols["charge"] = interned(14)
    cols["serial"] = interned(1)
    cols["seq"] = _i32(buf, sp[6], null=-(2**31))
    cols["x"] = _f64(buf, sp[8]) + 0.0
    cols["y"] = _f64(buf, sp[9]) + 0.0
    cols["z"] = _f64(buf, sp[10]) + 0.0
    cols["occ"] = _f64(buf, sp[11], null=1.0, bad=1.0)
    cols["bf"] = _f64(buf, sp[12], null=0.0, bad=0.0)
    cols["model"] = sp[15]["off"].astype(np.int64)
    return n, cols


def read_pdb_string(text: str, name: str) -> Structure:
    """``gemmi.read_structure`` of PDB text (chain parts merged, subchains assigned)."""
    from foldjet.data.structure.bg_gemmi_read import _populate

    st = Structure()
    st.name = name
    raw = _Raw()
    st._pdb = raw
    data = text if isinstance(text, bytes) else text.encode()
    for m in _REC.finditer(text if isinstance(text, str) else text.decode()):
        line = m.group(0)
        rec = line[:6]
        if rec == "SEQRES":
            cn = line[11:12].strip()
            if cn not in raw.seqres:
                raw.seqres[cn] = []
                raw.seqres_order.append(cn)
            raw.seqres[cn].extend(line[19:70].split())
        elif rec == "HEADER":
            raw.header = line[10:50].strip()
            raw.deposited = _iso_date(line[50:59])
        elif rec == "EXPDTA":
            raw.expdta = [x.strip() for x in line[10:].split(";") if x.strip()]
        elif rec in ("LINK  ", "SSBOND"):
            raw.links.append((rec, line))
        elif rec == "CRYST1":
            raw.cryst1 = line
        elif line.startswith("REMARK 350"):
            _remark350(raw, line)
    n, c = _pdb_columns(data)
    if n:
        g_ids, g_tbl = c["g"]
        nm_ids, nm_tbl = c["name"]
        a_ids, a_tbl = c["alt"]
        a_tbl = np.array(
            ["." if s in ("", " ") else s for s in a_tbl.tolist()], dtype=object
        )
        e_ids, e_tbl = c["elem"]
        e_names = e_tbl.tolist()
        if "" in e_names:
            # blank element column: guess from the atom name
            el_l = [e_names[i] for i in e_ids.tolist()]
            nm_l = nm_tbl[nm_ids].tolist()
            el_l = [e or _guess_element(nm) for e, nm in zip(el_l, nm_l, strict=True)]
            uniq = sorted(set(el_l))
            e_tbl = np.array(uniq, dtype=object)
            lut = {u: i for i, u in enumerate(uniq)}
            e_ids = np.array([lut[e] for e in el_l], np.int32)
        ch_ids, ch_tbl = c["charge"]
        charge = [0] * n
        if any(ch_tbl.tolist()):
            for i, s in enumerate(ch_tbl[ch_ids].tolist()):
                if len(s) == 2 and s[0] in "0123456789" and s[1] in "+-":
                    charge[i] = int(s[0]) * (1 if s[1] == "+" else -1)
        sr_ids, sr_tbl = c["serial"]
        serial = np.array(
            [
                int(s) if s.isdigit() else i + 1
                for i, s in enumerate(sr_tbl[sr_ids].tolist())
            ],
            np.int32,
        )
        i_ids, i_tbl = c["icode"]
        i_tbl = np.array(
            ["?" if s in ("", " ") else s for s in i_tbl.tolist()], dtype=object
        )
        model_ids = c["model"]
        m_uniq = np.unique(model_ids)
        m_tbl = np.array([str(int(k)) for k in m_uniq], dtype=object)
        m_ids = np.searchsorted(m_uniq, model_ids).astype(np.int32)
        z0 = np.zeros(n, np.int32)
        null_int = -(2**31)
        _populate(
            st,
            {},
            n,
            g_ids,
            g_tbl,
            e_ids,
            e_tbl,
            nm_ids,
            nm_tbl,
            a_ids,
            a_tbl,
            *c["res"],
            z0,
            np.array([""], dtype=object),
            z0,
            np.array([""], dtype=object),
            i_ids,
            i_tbl,
            *c["chain"],
            m_ids,
            m_tbl,
            null_int,
            np.full(n, null_int, np.int32),
            c["seq"],
            serial,
            c["x"].tolist(),
            c["y"].tolist(),
            c["z"].tolist(),
            c["occ"].astype(np.float32).tolist(),
            c["bf"].astype(np.float32).tolist(),
            charge,
        )
    _ = 0
    _cell_from_cryst1(st, raw)
    st.entities = _entities_from_seqres(raw)
    _merge_chain_parts(st)
    _assign_subchains(st)
    _connections_from_links(st, raw)
    st.assemblies = _assemblies_from_biomt(raw)
    return st


def _merge_chain_parts(st: Structure) -> None:
    for model in st.models:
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


def _cell_from_cryst1(st: Structure, raw: _Raw) -> None:
    if raw.cryst1:
        ln = raw.cryst1
        st.cell = tuple(float(ln[i : i + 9]) for i in (6, 15, 24)) + tuple(
            float(ln[i : i + 7]) for i in (33, 40, 47)
        )
        st.spacegroup_hm = ln[55:66].strip()


def _entities_from_seqres(raw: _Raw) -> list[Entity]:
    out = []
    for cn in raw.seqres_order:
        e = Entity(cn)
        e.entity_type = EntityType.Polymer
        e.full_sequence = list(raw.seqres[cn])
        out.append(e)
    return out


def _is_water(name: str) -> bool:
    return find_tabulated_residue(name).is_water()


def _assign_subchains(st: Structure) -> None:
    """Polymer residues of a chain are ``<chain>xp``, waters ``<chain>xw``, every other residue its own ``<chain>x<k>``."""
    for model in st.models:
        for ch in model.chains:
            rs = ch.residues
            last_atom = -1
            for i, r in enumerate(rs):
                if r.het_flag == "A":
                    last_atom = i
            k = 0
            for i, r in enumerate(rs):
                if i <= last_atom:
                    r.subchain = f"{ch.name}xp"
                elif _is_water(r.name):
                    r.subchain = f"{ch.name}xw"
                else:
                    k += 1
                    r.subchain = f"{ch.name}x{_ligand_suffix(k)}"
    # SEQRES entities own the polymer subchain of their chain
    for e in st.entities:
        e.subchains = (
            [f"{e.name}xp"]
            if any(
                r.subchain == f"{e.name}xp"
                for m in st.models[:1]
                for c in m.chains
                for r in c.residues
            )
            else []
        )


def _connections_from_links(st: Structure, raw: _Raw) -> None:
    for rec, line in raw.links:
        if rec == "LINK  ":
            a = (
                line[12:16].strip(),
                line[16:17],
                line[17:20].strip(),
                line[21:22].strip(),
                line[22:26].strip(),
                line[26:27],
            )
            b = (
                line[42:46].strip(),
                line[46:47],
                line[47:50].strip(),
                line[51:52].strip(),
                line[52:56].strip(),
                line[56:57],
            )
            kind = ConnectionType.Covale
            if a[0] in (
                "ZN",
                "MG",
                "FE",
                "CA",
                "MN",
                "NA",
                "K",
                "CU",
                "CO",
                "NI",
                "CD",
                "HG",
            ) or b[0] in (
                "ZN",
                "MG",
                "FE",
                "CA",
                "MN",
                "NA",
                "K",
                "CU",
                "CO",
                "NI",
                "CD",
                "HG",
            ):
                kind = ConnectionType.MetalC
        else:
            a = (
                "SG",
                " ",
                "CYS",
                line[15:16].strip(),
                line[17:21].strip(),
                line[21:22],
            )
            b = (
                "SG",
                " ",
                "CYS",
                line[29:30].strip(),
                line[31:35].strip(),
                line[35:36],
            )
            kind = ConnectionType.Disulf
        con = Connection()
        con.type = kind
        con.name = ""
        for p, t in ((con.partner1, a), (con.partner2, b)):
            p.atom_name, alt, p.res_id.name, p.chain_name, num, ic = t
            p.altloc = "\0" if alt in (" ", "") else alt
            p.res_id.seqid = SeqId(int(num) if num else None, _icode(ic))
        con.asu = Asu.Same
        st.connections.append(con)
    # names as gemmi numbers them
    cov = dis = met = 0
    for c in st.connections:
        if c.type == ConnectionType.Disulf:
            dis += 1
            c.name = f"disulf{dis}"
        elif c.type == ConnectionType.MetalC:
            met += 1
            c.name = f"metalc{met}"
        else:
            cov += 1
            c.name = f"covale{cov}"


def _remark350(raw: _Raw, line: str) -> None:
    m = re.match(r"REMARK 350 BIOMOLECULE:\s*(\S+)", line)
    if m:
        raw._cur = m.group(1)
        raw.biomt.setdefault(raw._cur, {})
        return
    m = re.match(r"REMARK 350 APPLY THE FOLLOWING TO CHAINS:\s*(.*)", line)
    if m and hasattr(raw, "_cur"):
        raw._chains = [
            c.strip() for c in m.group(1).replace(" ", "").split(",") if c.strip()
        ]
        return
    m = re.match(r"REMARK 350\s+AND CHAINS:\s*(.*)", line)
    if m and hasattr(raw, "_chains"):
        raw._chains += [
            c.strip() for c in m.group(1).replace(" ", "").split(",") if c.strip()
        ]
        return
    m = re.match(
        r"REMARK 350\s+BIOMT([123])\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line
    )
    if m and hasattr(raw, "_cur"):
        row, op = int(m.group(1)), int(m.group(2))
        ops = raw.biomt[raw._cur].setdefault(op, [[], [], []])
        ops[row - 1] = [float(m.group(i)) for i in (3, 4, 5, 6)]
        raw.biomt_chains.setdefault(raw._cur, [])
        gen_key = (raw._cur, tuple(getattr(raw, "_chains", [])))
        raw.__dict__.setdefault("_gens", {}).setdefault(gen_key, []).append(
            op
        ) if op not in raw.__dict__.get("_gens", {}).get(gen_key, []) else None


def _assemblies_from_biomt(raw: _Raw):
    from foldjet.data.structure.bg_gemmi_read import (
        Assembly,
        Generator,
        Operator,
    )

    gens = raw.__dict__.get("_gens", {})
    out: dict[str, Assembly] = {}
    for (bio, chains), ops in gens.items():
        asm = out.setdefault(bio, Assembly(bio))
        g = Generator()
        g.chains = list(chains)
        for op in ops:
            rows = raw.biomt[bio][op]
            mat = np.array([r[:3] for r in rows])
            vec = np.array([r[3] for r in rows])
            g.operators.append(Operator(str(op), mat, vec))
        asm.generators.append(g)
    return list(out.values())


# ------------------------------------------------------------------------------------ setup_entities
def _polymer_type_of(names: list[str]) -> PolymerType:
    kinds = [find_tabulated_residue(n).kind for n in names]
    aa = sum(k in (ResidueKind.AA, ResidueKind.PAA, ResidueKind.MAA) for k in kinds)
    dna = sum(k == ResidueKind.DNA for k in kinds)
    rna = sum(k == ResidueKind.RNA for k in kinds)
    if aa and not (dna or rna):
        return PolymerType.PeptideL
    if aa:
        return PolymerType.PeptideL
    if dna and rna:
        return PolymerType.DnaRnaHybrid
    if dna:
        return PolymerType.Dna
    if rna:
        return PolymerType.Rna
    return PolymerType.Unknown


def setup_entities(self: Structure) -> None:
    """Entity types, polymer types, ligand / water entities and deduplication, as gemmi does for PDB input."""
    if not self.models:
        return
    # polymers: by SEQRES entity (named like the chain)
    poly: list[Entity] = []
    for e in self.entities:
        if e.entity_type == EntityType.Polymer:
            e.polymer_type = _polymer_type_of(e.full_sequence)
            poly.append(e)
    # deduplicate polymer entities with equal sequences
    kept: list[Entity] = []
    for e in poly:
        same = next(
            (
                k
                for k in kept
                if k.full_sequence == e.full_sequence
                and k.polymer_type == e.polymer_type
            ),
            None,
        )
        if same is None:
            kept.append(e)
        else:
            same.subchains.extend(e.subchains)
    # ligands and waters, in order of first appearance
    ligands: dict[str, Entity] = {}
    for ch in self.models[0].chains:
        for r in ch.residues:
            if r.subchain.endswith("xp"):
                continue
            key = "\0water" if r.subchain.endswith("xw") else r.name
            e = ligands.get(key)
            if e is None:
                if key == "\0water":
                    e = Entity("water")
                    e.entity_type = EntityType.Water
                else:
                    e = Entity(r.name + "!")
                    e.entity_type = EntityType.NonPolymer
                ligands[key] = e
            if r.subchain not in e.subchains:
                e.subchains.append(r.subchain)
    self.entities = kept + list(ligands.values())
    by_sub = {s: e for e in self.entities for s in e.subchains}
    for model in self.models:
        for ch in model.chains:
            for r in ch.residues:
                e = by_sub.get(r.subchain)
                if e is not None:
                    r.entity_type = e.entity_type


# ------------------------------------------------------------------------------------ alignment
class AlignmentScoring:
    def __init__(
        self,
        match=1,
        mismatch=-1,
        gapo=-1,
        gape=-1,
        good_gapo=0,
        bad_gapo=-2,
        score_matrix=None,
        matrix_encoding=None,
    ) -> None:
        self.match = match
        self.mismatch = mismatch
        self.gapo = gapo
        self.gape = gape
        self.good_gapo = good_gapo
        self.bad_gapo = bad_gapo


class AlignmentResult:
    def __init__(self, match_string: str, score: int) -> None:
        self.match_string = match_string
        self.score = score


def _connected(prev: Residue, cur: Residue) -> bool:
    """Whether two consecutive polymer residues are bonded (C - N or O3' - P within 2 A)."""

    def atom(r, nm):
        return next((a for a in r.atoms if a.name == nm), None)

    for a_name, b_name in (("C", "N"), ("O3'", "P")):
        a, b = atom(prev, a_name), atom(cur, b_name)
        if a is not None and b is not None:
            return a.pos.dist(b.pos) < 2.0
    return False


def align_sequence_to_polymer(
    full_seq, polymer, polymer_type, scoring=None
) -> AlignmentResult:
    """Align the polymer's residue names onto the full sequence (affine gaps, free ends of the sequence)."""
    sc = scoring or AlignmentScoring()
    q = list(full_seq)
    t = [r.name for r in polymer]
    _n, m = len(q), len(t)
    gapo = [sc.bad_gapo] * (m + 1)
    for i in range(1, m):
        gapo[i] = (
            sc.bad_gapo if _connected(polymer[i - 1], polymer[i]) else sc.good_gapo
        )
    from foldjet.data.structure.bg_native import align

    ids: dict[str, int] = {}
    qi = [ids.setdefault(x, len(ids)) for x in q]
    ti = [ids.setdefault(x, len(ids)) for x in t]
    return AlignmentResult(
        align(qi, ti, gapo, sc.match, sc.mismatch, sc.gapo, sc.gape), 0
    )


# ------------------------------------------------------------------------------------ block
class StructureBlock(bg_cif.Block):
    """What ``Structure.make_mmcif_block()`` returns for a structure read from a PDB file: the parser reads the
    metadata through ``find`` and the structure itself through :func:`make_structure_from_block`.
    """

    def __init__(self, st: Structure) -> None:
        super().__init__(st.name)
        self.structure = st
        raw: _Raw = st._pdb
        q = bg_cif.quote
        rows = [("_pdbx_database_status.recvd_initial_deposition_date", raw.deposited)]
        for tag, value in rows:
            if value:
                self.set_pair(tag, value)
        if raw.expdta:
            loop = self.init_loop("_exptl.", ["entity_id", "method"])
            for m in raw.expdta:
                loop.add_row([q(st.name.upper()), q(m)])
        loop = self.init_loop(
            "_entity_poly_seq.", ["entity_id", "num", "mon_id", "hetero"]
        )
        for e in st.entities:
            if e.entity_type == EntityType.Polymer:
                for i, n in enumerate(e.full_sequence, 1):
                    loop.add_row([q(e.name), str(i), q(n), "?"])


def make_mmcif_block(self: Structure) -> StructureBlock:
    return StructureBlock(self)


def structure_from_block(block: StructureBlock) -> Structure:
    """The structure the mmCIF writer + reader give back: same residues, entity ids written as the entity names."""
    import copy

    st = block.structure
    out = Structure()
    out.name = st.name
    out.entities = copy.deepcopy(st.entities)
    out.connections = copy.deepcopy(st.connections)
    out.assemblies = st.assemblies
    out.cell = st.cell
    out.spacegroup_hm = st.spacegroup_hm
    by_sub = {s: e for e in out.entities for s in e.subchains}
    _mk_atom, _mk_pos = Atom._make, Position._make
    for model in st.models:
        nm = Model(model.num)
        for ch in model.chains:
            nc = Chain(ch.name)
            for r in ch.residues:
                nr = Residue()
                nr.name, nr.seqid, nr.label_seq, nr.subchain = (
                    r.name,
                    r.seqid,
                    r.label_seq,
                    r.subchain,
                )
                nr.het_flag, nr.segment, nr.flag = r.het_flag, r.segment, r.flag
                e = by_sub.get(r.subchain)
                nr.entity_id = e.name if e is not None else ""
                nr.entity_type = e.entity_type if e is not None else EntityType.Unknown
                nr._atoms, nr._src, nr._serial_base = r._atoms, r._src, r._serial_base
                nc.residues.append(nr)
            nm.chains.append(nc)
        out.models.append(nm)
    return out


def read_structure_pdb(path) -> Structure:
    p = Path(str(path))
    text = p.read_text()
    return read_pdb_string(text, p.name.split(".")[0])
