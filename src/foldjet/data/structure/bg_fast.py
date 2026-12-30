"""Whole-function replacements for the two BoltzGen routines that dominate per-design host CPU.

``fast_to_mmcif`` replaces ``boltzgen.data.write.mmcif.to_mmcif`` and ``fast_mmcif_from_block`` replaces
``boltzgen.data.parse.mmcif.mmcif_from_block``.  Both work on numpy columns and one native formatting call; they
return exactly what upstream returns (text byte for byte, arrays bit for bit) for the inputs they handle and hand
every other input (non-polymer chains in a parsed file, assemblies, altlocs, designs with fake atoms, ...) to the
original function, so no behaviour is lost.  Registered by ``bg_compat.enable`` through an import hook.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections import defaultdict

import numpy as np

from foldjet.data.structure import bg_cif, bg_gemmi
from foldjet.data.structure.bg_native import format_atom_site

_q = bg_cif.quote


def _write_rows(rows: list[str]) -> str:
    return "".join(rows)


def _empty_aware(tags: list[str], rows: list[str]) -> str:
    if not rows:
        return "\n"
    return "\nloop_\n" + "".join(t + "\n" for t in tags) + "".join(rows)


def make_fast_to_mmcif(orig, mod):
    const = mod.const
    elem_from_name = mod.elem_from_name
    is_fake = mod.is_fake_or_mask_atom_name
    map_ids = mod.map_chain_names_unique
    nonpoly = const.chain_type_ids["NONPOLYMER"]
    covalent = const.bond_type_ids["COVALENT"]
    ent_tags = ["_entity.id", "_entity.type"]
    pol_tags = [
        "_entity_poly.entity_id",
        "_entity_poly.type",
        "_entity_poly.pdbx_strand_id",
        "_entity_poly.pdbx_seq_one_letter_code",
    ]
    asym_tags = ["_struct_asym.id", "_struct_asym.entity_id"]
    conn_tags = ["_struct_conn.id", "_struct_conn.conn_type_id"]
    for p in ("1", "2"):
        conn_tags += [
            f"_struct_conn.ptnr{p}_label_asym_id",
            f"_struct_conn.ptnr{p}_label_comp_id",
            f"_struct_conn.ptnr{p}_label_seq_id",
            f"_struct_conn.ptnr{p}_label_atom_id",
            f"_struct_conn.pdbx_ptnr{p}_label_alt_id",
            f"_struct_conn.ptnr{p}_auth_asym_id",
            f"_struct_conn.ptnr{p}_auth_seq_id",
            f"_struct_conn.pdbx_ptnr{p}_PDB_ins_code",
            f"_struct_conn.ptnr{p}_symmetry",
        ]
    conn_tags += ["_struct_conn.details", "_struct_conn.pdbx_dist_value"]
    site_tags = [
        "_atom_site." + t
        for t in [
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
        ]
    ]
    eps_tags = [
        "_entity_poly_seq." + t for t in ("entity_id", "num", "mon_id", "hetero")
    ]
    scheme_tags = [
        "_pdbx_poly_seq_scheme." + t
        for t in [
            "asym_id",
            "entity_id",
            "seq_id",
            "mon_id",
            "pdb_seq_num",
            "auth_seq_num",
            "pdb_mon_id",
            "auth_mon_id",
            "pdb_strand_id",
            "pdb_ins_code",
            "hetero",
        ]
    ]
    qa_tags = [
        "_ma_qa_metric." + t
        for t in [
            "id",
            "name",
            "description",
            "type",
            "mode",
            "type_other_details",
            "software_group_id",
        ]
    ]
    qal_tags = [
        "_ma_qa_metric_local." + t
        for t in [
            "ordinal_id",
            "model_id",
            "label_asym_id",
            "label_seq_id",
            "label_comp_id",
            "metric_id",
            "metric_value",
        ]
    ]
    head = (
        "data_model\n_entry.id model\n\n_cell.entry_id model\n_cell.length_a 1\n_cell.length_b 1\n_cell.length_c 1\n"
        "_cell.angle_alpha 90\n_cell.angle_beta 90\n_cell.angle_gamma 90\n\n_symmetry.entry_id model\n"
        "_symmetry.space_group_name_H-M ''\n"
    )
    ptype = {
        const.chain_type_ids["DNA"]: (
            "polydeoxyribonucleotide",
            bg_gemmi.ResidueKind.DNA,
        ),
        const.chain_type_ids["RNA"]: ("polyribonucleotide", bg_gemmi.ResidueKind.RNA),
        const.chain_type_ids["PROTEIN"]: ("polypeptide(L)", bg_gemmi.ResidueKind.AA),
    }
    std_cache: dict[str, bool] = {}
    qcache: dict[str, str] = {}

    def _qc(s):
        r = qcache.get(s)
        if r is None:
            r = qcache[s] = _q(s)
        return r

    elem_cache: dict[tuple, str] = {}
    unames: dict[str, str] = {}
    ordinals: dict[str, int] = {}

    def fast_to_mmcif(
        structure,
        write_fake_atoms=False,
        poly_seq_scheme=True,
        plddt_cols=True,
        design_coloring=False,
        color_features=None,
    ):
        if write_fake_atoms or design_coloring:
            return orig(
                structure,
                write_fake_atoms,
                poly_seq_scheme,
                plddt_cols,
                design_coloring,
                color_features,
            )
        chains, residues, atoms = structure.chains, structure.residues, structure.atoms
        coords_all = structure.coords["coords"]
        mapped = map_ids(chains, strip_digits=True)
        old_to_new = {c["name"].item(): n for c, n in zip(chains, mapped, strict=True)}
        n_chains = len(chains)
        c_res_idx = chains["res_idx"].tolist()
        c_res_num = chains["res_num"].tolist()
        c_type = chains["mol_type"].tolist()
        r_name = residues["name"]
        r_idx = residues["res_idx"]
        r_present = residues["is_present"]
        # ---- entities
        entity_of: dict[str, str] = {}
        key_to_id: dict[tuple, str] = {}
        ent_rows: list[
            tuple[str, int, int]
        ] = []  # (entity id, chain type, first chain index)
        for ci in range(n_chains):
            s, e = c_res_idx[ci], c_res_idx[ci] + c_res_num[ci]
            key = (c_type[ci], r_name[s:e].tobytes(), r_idx[s:e].tobytes())
            eid = key_to_id.get(key)
            if eid is None:
                eid = key_to_id[key] = str(len(key_to_id) + 1)
                ent_rows.append((eid, c_type[ci], ci))
            entity_of[mapped[ci]] = eid
        # ---- per chain residue / atom selection
        n_res_all = []
        present_res = []  # global residue indices written
        res_chain = []
        for ci in range(n_chains):
            s, e = c_res_idx[ci], c_res_idx[ci] + c_res_num[ci]
            sel = np.flatnonzero(r_present[s:e]) + s
            present_res.append(sel)
            res_chain.append(np.full(len(sel), ci, np.int32))
            n_res_all.append(len(sel))
        pres = np.concatenate(present_res) if present_res else np.zeros(0, np.int64)
        if len(pres) == 0:
            return orig(
                structure,
                write_fake_atoms,
                poly_seq_scheme,
                plddt_cols,
                design_coloring,
                color_features,
            )
        rc = np.concatenate(res_chain)
        a0 = residues["atom_idx"][pres].astype(np.int64)
        an = residues["atom_num"][pres].astype(np.int64)
        total = int(an.sum())
        starts = np.cumsum(an) - an
        aidx = np.repeat(a0 - starts, an) + np.arange(total)
        res_of_atom = np.repeat(np.arange(len(pres)), an)
        keep = atoms["is_present"][aidx]
        a_names = atoms["name"][aidx]
        # fake / mask atoms of polymer chains
        uniq_names, inv = np.unique(a_names, return_inverse=True)
        mol_of_atom = np.asarray(c_type, np.int64)[rc][res_of_atom]
        fake_u = np.zeros((len(uniq_names), 2), bool)
        for ui, nm in enumerate(uniq_names.tolist()):
            fake_u[ui, 0] = is_fake(nm, 0)
        keep &= ~(fake_u[inv, 0] & (mol_of_atom != nonpoly))
        kept = np.flatnonzero(keep)
        aidx = aidx[kept]
        res_of_atom = res_of_atom[kept]
        a_names = a_names[kept]
        names_u, inv = np.unique(a_names, return_inverse=True)
        q_names = [(_q(n)) for n in names_u.tolist()]
        names_q = np.array(q_names, dtype=object)[inv].tolist()
        res_names_atom = r_name[pres][res_of_atom]
        pair = np.char.add(np.char.add(a_names, "|"), res_names_atom)
        pu, pinv = np.unique(pair, return_inverse=True)
        el_names = []
        for p_ in pu.tolist():
            an_, rn_ = p_.split("|")
            el = elem_cache.get((an_, rn_))
            if el is None:
                el = elem_cache[(an_, rn_)] = elem_from_name(an_, rn_)
            el_names.append(el)
        el_u = []
        for el in el_names:
            u = unames.get(el)
            if u is None:
                elt = bg_gemmi.Element(el)
                u = unames[el] = elt.uname()
                ordinals[el] = elt.ordinal
            el_u.append(u)
        elems = np.array(el_u, dtype=object)[pinv].tolist()
        n_kept = len(aidx)
        co = coords_all[aidx].astype(np.float64)
        bfac = atoms["bfactor"][aidx].astype(np.float64)
        # ---- residue level strings
        ch_ids = [mapped[i] for i in rc.tolist()]
        pres_names = r_name[pres].tolist()
        pres_idx = r_idx[pres].tolist()
        groups = []
        mids = []
        tails = []
        for rn, ri, cid in zip(pres_names, pres_idx, ch_ids, strict=True):
            st = std_cache.get(rn)
            if st is None:
                st = std_cache[rn] = bg_gemmi.find_tabulated_residue(rn).is_standard()
            groups.append("ATOM" if st else "HETATM")
            seq = ri + 1
            mids.append(f"{_qc(rn)} {_qc(cid)} {entity_of[cid]} {seq} ?")
            tails.append(f"{seq} {_qc(cid)} 1")
        site = format_atom_site(
            (co[:, 0], co[:, 1], co[:, 2]),
            np.ones(n_kept),
            bfac.astype(np.float32).astype(np.float64),
            res_of_atom,
            names_q,
            elems,
            ["."] * n_kept,
            ["?"] * n_kept,
            groups,
            mids,
            tails,
        )
        # ---- entities text
        ent_loop = [
            f"{e} {'non-polymer' if t == nonpoly else 'polymer'}\n"
            for e, t, _ in ent_rows
        ]
        poly_rows = []
        eps_rows = []
        label_seq: dict[str, list[int]] = {}
        for e, t, ci in ent_rows:
            if t == nonpoly:
                continue
            s, en = c_res_idx[ci], c_res_idx[ci] + c_res_num[ci]
            names = r_name[s:en].tolist()
            text, kind = ptype[t]
            seq1 = bg_gemmi.pdbx_one_letter_code(names, kind)
            poly_rows.append(f"{e} {text} ? {_q(seq1)}\n")
            label_seq[e] = (r_idx[s:en] + 1).tolist()
            for i, nm in enumerate(names):
                eps_rows.append(f"{e} {label_seq[e][i]} {_q(nm)} ?\n")
        # ---- struct_conn
        conn_rows = []
        types = set()
        n_cov = n_dis = 0
        bonds = structure.bonds
        if len(bonds):
            sel = bonds["type"] == covalent
            written = {int(g): k for k, g in enumerate(pres.tolist())}
            atom_names_all = atoms["name"]
            for b in bonds[sel]:
                r1, r2 = int(b["res_1"]), int(b["res_2"])
                ch1, ch2 = int(b["chain_1"]), int(b["chain_2"])
                a1, a2 = int(b["atom_1"]), int(b["atom_2"])
                p1n, p2n = atom_names_all[a1].item(), atom_names_all[a2].item()
                if p1n == "SG" and p2n == "SG":
                    n_dis += 1
                    kind, name = "disulf", f"disulf{n_dis}"
                else:
                    n_cov += 1
                    kind, name = "covale", f"covale{n_cov}"
                types.add(kind)
                row = [_q(name), kind]
                poss = []
                for ri_, ch_, an_ in ((r1, ch1, p1n), (r2, ch2, p2n)):
                    cname = old_to_new[chains["name"][ch_].item()]
                    rname = r_name[ri_].item()
                    seq = int(r_idx[ri_]) + 1
                    found = None
                    if ri_ in written:
                        s_ = int(residues["atom_idx"][ri_])
                        for ai in range(s_, s_ + int(residues["atom_num"][ri_])):
                            if (
                                atoms["is_present"][ai]
                                and atom_names_all[ai].item() == an_
                                and not is_fake(an_, c_type[ch_])
                            ):
                                found = coords_all[ai].astype(np.float64)
                                break
                    poss.append(found)
                    isf = ri_ in written
                    row += [
                        _q(cname) if isf else "?",
                        _q(rname),
                        str(seq) if isf else "?",
                        _q(an_),
                        "?",
                        _q(cname),
                        str(seq),
                        "?",
                        "1_555",
                    ]
                d = None
                if poss[0] is not None and poss[1] is not None:
                    d = float(np.sqrt(((poss[0] - poss[1]) ** 2).sum()))
                    # gemmi sums squares left to right in double: reproduce the order
                    d = (
                        float(
                            (poss[0][0] - poss[1][0]) ** 2
                            + (poss[0][1] - poss[1][1]) ** 2
                            + (poss[0][2] - poss[1][2]) ** 2
                        )
                    ) ** 0.5
                row += ["?", f"{d:.4f}" if d else "?"]
                conn_rows.append(" ".join(row) + "\n")
        conn_type_rows = [t + "\n" for t in sorted(types)]
        el_ord = sorted({ordinals[e] for e in set(el_names)})
        atype_rows = [bg_gemmi.Element(o).uname() + "\n" for o in el_ord]
        asym_rows = [f"{cid} {eid}\n" for cid, eid in sorted(entity_of.items())]
        out = [
            head,
            _empty_aware(ent_tags, ent_loop),
            _empty_aware(pol_tags, poly_rows),
            "\n",
            "\n",
        ]
        out += [
            _empty_aware(asym_tags, asym_rows),
            _empty_aware(conn_tags, conn_rows),
            _empty_aware(["_struct_conn_type.id"], conn_type_rows),
        ]
        out += [
            _empty_aware(["_atom_type.symbol"], atype_rows),
            _empty_aware(eps_tags, eps_rows),
        ]
        out += ["\nloop_\n" + "".join(t + "\n" for t in site_tags) + site]
        mol_poly = [t != nonpoly for t in c_type]
        if poly_seq_scheme:
            rows = []
            for ci in range(n_chains):
                if not mol_poly[ci]:
                    continue
                cid = mapped[ci]
                eid = entity_of[cid]
                s, en = c_res_idx[ci], c_res_idx[ci] + c_res_num[ci]
                ls = label_seq[eid]
                nm = r_name[s:en].tolist()
                pr = r_present[s:en].tolist()
                ri = r_idx[s:en].tolist()
                for k in range(en - s):
                    a = str(ri[k] + 1)
                    pm = nm[k] if pr[k] else "?"
                    rows.append(
                        f"{cid} {eid} {ls[k]} {nm[k]} {a} {a} {pm} {pm} {cid} . n\n"
                    )
            out.append(_empty_aware(scheme_tags, rows))
        if plddt_cols:
            out.append(
                _empty_aware(qa_tags, ["1 pLDDT 'Predicted lddt' pLDDT local . .\n"])
            )
            rows = []
            for ci in range(n_chains):
                if not mol_poly[ci]:
                    continue
                cid = mapped[ci]
                s, en = c_res_idx[ci], c_res_idx[ci] + c_res_num[ci]
                gl = np.arange(s, en)
                gl = gl[r_present[s:en]]
                if len(gl) == 0:
                    continue
                first_b = atoms["bfactor"][residues["atom_idx"][gl]].tolist()
                nm = r_name[gl].tolist()
                ri = r_idx[gl].tolist()
                for k in range(len(gl)):
                    rows.append(
                        f"{len(rows) + 1} 1 {cid} {ri[k] + 1} {nm[k]} 1 {first_b[k] * 100:.3f}\n"
                    )
            out.append(_empty_aware(qal_tags, rows))
        return "".join(out)

    return fast_to_mmcif


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, loader, patch) -> None:
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        self._patch(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self, patches: dict) -> None:
        self._patches = patches

    def find_spec(self, name, path, target=None):
        patch = self._patches.get(name)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchLoader(spec.loader, patch)
                return spec
        return None


def _patch_writer(mod) -> None:
    mod.to_mmcif = make_fast_to_mmcif(mod.to_mmcif, mod)


def _patch_parser(mod) -> None:
    from foldjet.data.structure import bg_fast_parse

    bg_fast_parse.patch(mod)


def install_hooks() -> None:
    if any(isinstance(f, _PatchFinder) for f in sys.meta_path):
        return
    patches = {
        "boltzgen.data.write.mmcif": _patch_writer,
        "boltzgen.data.parse.mmcif": _patch_parser,
    }
    sys.meta_path.insert(0, _PatchFinder(patches))


_unused = (defaultdict, importlib.machinery)
