"""``mmcif_from_block`` for blocks that are pure standard polymers (every design BoltzGen writes): the structure arrays are
built from numpy columns of the native reader, with no per-atom Python.  Anything else (non-polymer entities, waters,
hydrogens, altlocs, assemblies, several models, non-standard or unknown residues, odd numbering) is handed to the
original function, so results are identical by construction where this path runs and unchanged elsewhere.
"""

from __future__ import annotations

import numpy as np

from foldjet.data.structure import bg_cif, bg_gemmi
from foldjet.data.structure.bg_native import FastColumns, intern_spans
from foldjet.data.structure.io import _f64, _i32


class _Fallback(Exception):
    pass


def patch(mod) -> None:
    orig = mod.mmcif_from_block
    const = mod.const
    data_mod = mod  # holds Atom, Bond, ... dtypes
    tokens = const.tokens
    token_ids = const.token_ids
    ref_atoms = const.ref_atoms
    # global atom-name ids over every reference atom list
    name_id: dict[str, int] = {}
    for t in tokens:
        for nm in ref_atoms.get(t, ()):
            name_id.setdefault(nm, len(name_id))
    UNKNOWN = 1023
    assert len(name_id) < UNKNOWN
    ref_ids = {
        t: np.array([name_id[nm] for nm in ref_atoms[t]], np.int64)
        for t in tokens
        if t in ref_atoms
    }
    ref_cnt = {t: len(ref_atoms[t]) for t in ref_ids}
    center = const.res_to_center_atom_id
    disto = const.res_to_disto_atom_id
    arg_idx = (
        [ref_atoms["ARG"].index(n) for n in ("CD", "NH1", "NH2")]
        if "ARG" in ref_atoms
        else None
    )
    chain_type_ids = const.chain_type_ids
    cov_type = const.bond_type_ids["COVALENT"]
    tok_set = set(tokens)
    seq_cache: dict[tuple, str] = {}

    def fast(block, mols, moldir=None, use_assembly=True, use_original_res_idx=False):
        try:
            return _fast(block)
        except _Fallback:
            return orig(block, mols, moldir, use_assembly, use_original_res_idx)

    def _col(block, tag):
        cat, _, item = tag.lstrip("_").partition(".")
        fc = block.__dict__.get("_fc")
        if fc is None:
            fc = block._fc = FastColumns(block._native)
        ci, items = fc.category(block._lower.get(cat.lower(), cat))
        if ci < 0 or item.lower() not in items:
            return []
        ids, table = intern_spans(
            block._native._buf.address, fc.spans(ci, items[item.lower()])
        )
        return np.array(table, dtype=object)[ids].tolist() if len(table) else []

    def _fast(block):
        if not isinstance(block, bg_cif.NativeBlock):
            raise _Fallback
        nat = block._native
        low = block._lower
        for need in (
            "atom_site",
            "entity",
            "entity_poly",
            "entity_poly_seq",
            "struct_asym",
        ):
            if need not in low:
                raise _Fallback
        if "pdbx_struct_assembly_gen" in low or "pdbx_struct_assembly" in low:
            raise _Fallback
        cat = low["atom_site"]
        fc = block.__dict__.get("_fc")
        if fc is None:
            fc = block._fc = FastColumns(nat)
        ci, items = fc.category(cat)
        for need in (
            "label_atom_id",
            "label_comp_id",
            "label_asym_id",
            "label_seq_id",
            "auth_asym_id",
            "auth_seq_id",
            "cartn_x",
            "cartn_y",
            "cartn_z",
        ):
            if need not in items:
                raise _Fallback
        n = len(fc.spans(ci, 0))
        if n == 0:
            raise _Fallback
        addr = nat._buf.address

        def interned(item):
            ids, table = intern_spans(addr, fc.spans(ci, items[item]))
            return ids, np.array(table, dtype=object)

        # no hydrogens / altlocs / waters / several models
        if "type_symbol" in items:
            _e_ids, e_t = interned("type_symbol")
            if any(s.upper() in ("H", "D") for s in e_t.tolist()):
                raise _Fallback
        if "label_alt_id" in items:
            _, a_t = interned("label_alt_id")
            if any(s not in (".", "?") for s in a_t.tolist()):
                raise _Fallback
        if "pdbx_pdb_model_num" in items:
            _, m_t = interned("pdbx_pdb_model_num")
            if len(m_t) != 1:
                raise _Fallback
        c_ids, c_t = interned("label_comp_id")
        for s in c_t.tolist():
            if s not in tok_set:
                raise _Fallback
        s_ids, s_t = interned("label_asym_id")
        ch_ids, ch_t = interned("auth_asym_id")
        nm_ids, nm_t = interned("label_atom_id")
        null = -(2**31)
        lseq = _i32(nat._buf, fc.spans(ci, items["label_seq_id"]), null=null)
        aseq = _i32(nat._buf, fc.spans(ci, items["auth_seq_id"]), null=null)
        if (lseq == null).any() or (aseq == null).any():
            raise _Fallback
        ins, ins_t = (
            interned("pdbx_pdb_ins_code")
            if "pdbx_pdb_ins_code" in items
            else (np.zeros(n, np.int32), np.array(["?"], dtype=object))
        )
        x = _f64(nat._buf, fc.spans(ci, items["cartn_x"])) + 0.0
        y = _f64(nat._buf, fc.spans(ci, items["cartn_y"])) + 0.0
        z = _f64(nat._buf, fc.spans(ci, items["cartn_z"])) + 0.0
        bf = (
            (_f64(nat._buf, fc.spans(ci, items["b_iso_or_equiv"])) + 0.0).astype(
                np.float32
            )
            if "b_iso_or_equiv" in items
            else np.zeros(n, np.float32)
        )
        # entities
        ent_id = _col(block, "_entity.id")
        ent_type = _col(block, "_entity.type")
        if any(bg_cif.unquote(t).lower() != "polymer" for t in ent_type):
            raise _Fallback
        poly_id = [bg_cif.unquote(v) for v in _col(block, "_entity_poly.entity_id")]
        poly_type = [
            bg_cif.unquote(v).lower() for v in _col(block, "_entity_poly.type")
        ]
        ptype = {}
        for pid, pt in zip(poly_id, poly_type, strict=True):
            if pt == "polypeptide(l)":
                ptype[pid] = "PROTEIN"
            elif pt == "polydeoxyribonucleotide":
                ptype[pid] = "DNA"
            elif pt == "polyribonucleotide":
                ptype[pid] = "RNA"
            else:
                raise _Fallback
        ent_names = [bg_cif.unquote(v) for v in ent_id]
        if set(ent_names) != set(ptype):
            raise _Fallback
        ent_index = {nm: i for i, nm in enumerate(ent_names)}
        sa_id = [bg_cif.unquote(v) for v in _col(block, "_struct_asym.id")]
        sa_ent = [bg_cif.unquote(v) for v in _col(block, "_struct_asym.entity_id")]
        sub_entity = dict(zip(sa_id, sa_ent, strict=True))
        eps: dict[str, tuple[list[int], list[str]]] = {}
        for e, num, mon in zip(
            _col(block, "_entity_poly_seq.entity_id"),
            _col(block, "_entity_poly_seq.num"),
            _col(block, "_entity_poly_seq.mon_id"),
            strict=True,
        ):
            d = eps.setdefault(bg_cif.unquote(e), ([], []))
            d[0].append(int(num))
            d[1].append(bg_cif.unquote(mon))
        for nm in ent_names:
            if nm not in eps:
                raise _Fallback
            for mon in eps[nm][1]:
                if mon not in tok_set:
                    raise _Fallback
        # residue boundaries
        chg = np.concatenate(([True], ch_ids[1:] != ch_ids[:-1]))
        resb = chg | np.concatenate(
            (
                [True],
                (aseq[1:] != aseq[:-1])
                | (ins[1:] != ins[:-1])
                | (c_ids[1:] != c_ids[:-1])
                | (s_ids[1:] != s_ids[:-1]),
            )
        )
        rstart = np.flatnonzero(resb)
        rend = np.append(rstart[1:], n)
        chain_start_mask = chg[rstart]
        # chain runs -> subchain runs
        r_sub = s_ids[rstart]
        np.cumsum(chain_start_mask) - 1
        sub_change = np.concatenate(
            ([True], (r_sub[1:] != r_sub[:-1]) | chain_start_mask[1:])
        )
        run_start = np.flatnonzero(sub_change)
        run_end = np.append(run_start[1:], len(rstart))
        # a chain name must not reappear (chain parts), nor a subchain
        chain_names_run = ch_t[ch_ids[rstart[run_start]]].tolist()
        sub_names_run = s_t[r_sub[run_start]].tolist()
        if len(set(sub_names_run)) != len(sub_names_run):
            raise _Fallback
        first_of_chain = chain_start_mask[run_start]
        auth_chain_seen = [
            nm
            for nm, f in zip(chain_names_run, first_of_chain.tolist(), strict=True)
            if f
        ]
        if len(set(auth_chain_seen)) != len(auth_chain_seen):
            raise _Fallback
        # per-run processing
        nm_name_ids = np.array(
            [name_id.get(s.upper(), UNKNOWN) for s in nm_t.tolist()], np.int64
        )[nm_ids]
        res_comp = c_t[c_ids[rstart]]
        res_aseq = aseq[rstart]
        res_ins_ids = ins[rstart]

        chain_rows = []
        res_rows = []
        coords_parts = []
        pres_parts = []
        b_parts = []
        name_parts = []
        sequences = {}
        sym_count: dict[int, int] = {}
        atom_idx = 0
        res_idx_glob = 0
        run_info = []  # per run: (subchain, chain_name, sequence names, J, matched residue ordinals (cif residue idx or -1))
        for r in range(len(run_start)):
            sub = sub_names_run[r]
            ent = sub_entity.get(sub)
            if ent is None or ent not in ptype:
                raise _Fallback
            J = np.array(eps[ent][0], np.int64)
            names = eps[ent][1]
            if len(J) > 1 and not (np.diff(J) > 0).all():
                raise _Fallback
            rs, re_ = int(run_start[r]), int(run_end[r])
            labels = lseq[rstart[rs:re_]].astype(np.int64)
            if len(labels) > 1 and not (np.diff(labels) > 0).all():
                raise _Fallback
            pos = np.searchsorted(J, labels)
            if (pos >= len(J)).any() or (
                J[np.minimum(pos, len(J) - 1)] != labels
            ).any():
                raise _Fallback
            if any(res_comp[rs + k] != names[int(pos[k])] for k in range(len(labels))):
                raise _Fallback
            S = len(names)
            res_of_seq = np.full(S, -1, np.int64)
            res_of_seq[pos] = np.arange(rs, re_)
            idx = J - 1
            if len(np.unique(idx)) != S:
                raise _Fallback
            toks = [token_ids[t] for t in names]
            cnt = np.array([ref_cnt[t] for t in names], np.int64)
            off = np.cumsum(cnt) - cnt
            tot = int(cnt.sum())
            ref_nid = np.concatenate([ref_ids[t] for t in names])
            seq_pos_of_ref = np.repeat(np.arange(S), cnt)
            # CIF atoms of this run keyed by (sequence position, name id)
            a_lo = int(rstart[rs])
            a_hi = int(rend[re_ - 1])
            atom_res = np.repeat(np.arange(rs, re_), rend[rs:re_] - rstart[rs:re_])
            atom_seq = pos[atom_res - rs]
            akey = atom_seq * 1024 + nm_name_ids[a_lo:a_hi]
            known = nm_name_ids[a_lo:a_hi] != UNKNOWN
            kk = akey[known]
            ki = np.flatnonzero(known) + a_lo
            order = np.argsort(kk, kind="stable")
            ks = kk[order]
            if len(ks) > 1 and (ks[1:] == ks[:-1]).any():
                raise _Fallback
            rkey = seq_pos_of_ref * 1024 + ref_nid
            p = np.searchsorted(ks, rkey)
            p_c = np.minimum(p, max(len(ks) - 1, 0))
            present = (ks[p_c] == rkey) if len(ks) else np.zeros(tot, bool)
            src = ki[order[p_c]] if len(ks) else np.zeros(tot, np.int64)
            cx = np.where(present, x[src] if len(ks) else 0.0, 0.0)
            cy = np.where(present, y[src] if len(ks) else 0.0, 0.0)
            cz = np.where(present, z[src] if len(ks) else 0.0, 0.0)
            cb = np.where(
                present, bf[src] if len(ks) else np.float32(0), np.float32(0)
            ).astype(np.float32)
            # ARG repair
            if arg_idx is not None:
                for sidx in [
                    i for i, t in enumerate(names) if t == "ARG" and res_of_seq[i] >= 0
                ]:
                    o = int(off[sidx])
                    icd, i1, i2 = (o + arg_idx[0], o + arg_idx[1], o + arg_idx[2])
                    if present[icd] and present[i1] and present[i2]:
                        d1 = np.linalg.norm(
                            np.array(
                                [cx[i1] - cx[icd], cy[i1] - cy[icd], cz[i1] - cz[icd]]
                            )
                        )
                        d2 = np.linalg.norm(
                            np.array(
                                [cx[i2] - cx[icd], cy[i2] - cy[icd], cz[i2] - cz[icd]]
                            )
                        )
                        if d1 > d2:
                            for arr in (cx, cy, cz):
                                arr[i1], arr[i2] = arr[i2], arr[i1]
            co = np.stack([cx, cy, cz], axis=1)
            coords_parts.append(co)
            pres_parts.append(present)
            b_parts.append(cb)
            name_parts.append(np.concatenate([np.array(ref_atoms[t]) for t in names]))
            mol = chain_type_ids[ptype[ent]]
            e_i = ent_index[ent]
            sym = sym_count.get(e_i, 0)
            chain_rows.append(
                (sub, mol, e_i, sym, r, atom_idx, tot, res_idx_glob, S, 0, 0)
            )
            sym_count[e_i] = sym + 1
            res_present = res_of_seq >= 0
            ct = np.array([center[t] for t in names], np.int64)
            dt = np.array([disto[t] for t in names], np.int64)
            res_rows.append(
                (
                    np.array(names),
                    np.array(toks, np.int8),
                    idx.astype(np.int32),
                    (atom_idx + off).astype(np.int32),
                    cnt.astype(np.int32),
                    (atom_idx + off + ct).astype(np.int32),
                    (atom_idx + off + dt).astype(np.int32),
                    res_present,
                )
            )
            seqkey = tuple(names)
            s1 = seq_cache.get(seqkey)
            if s1 is None:
                s1 = seq_cache[seqkey] = bg_gemmi.one_letter_code(names)
            sequences[sub] = s1
            run_info.append(
                (
                    sub,
                    chain_names_run[r],
                    names,
                    res_of_seq,
                    atom_idx,
                    off,
                    res_idx_glob,
                    ref_nid,
                )
            )
            atom_idx += tot
            res_idx_glob += S
        # ---- connections
        bonds = []
        chain_rows = [list(c) for c in chain_rows]
        sub_to_run = {ri[0]: k for k, ri in enumerate(run_info)}
        # (auth chain name, seqid text) -> subchain, over all residues
        auth_chain_of_res = ch_t[ch_ids[rstart]].tolist()
        res_ins_txt = np.array(
            [("" if s in ("?", ".") else s) for s in ins_t.tolist()], dtype=object
        )[res_ins_ids].tolist()
        sub_of_res = s_t[r_sub].tolist()
        subchain_map = {}
        for k in range(len(rstart)):
            subchain_map[
                (auth_chain_of_res[k], str(int(res_aseq[k])) + res_ins_txt[k].strip())
            ] = sub_of_res[k]
        sc_ids = _col(block, "_struct_conn.id")
        if sc_ids:
            from foldjet.data.structure.bg_gemmi_read import (
                _read_connections,
            )

            tmp = bg_gemmi.Structure()
            _read_connections(tmp, block)
            res_auth_in_run = []
            for ri in run_info:
                rs_map = {}
                res_of_seq = ri[3]
                for sp, rr in enumerate(res_of_seq.tolist()):
                    if rr >= 0:
                        rs_map.setdefault(
                            str(int(res_aseq[rr])) + res_ins_txt[rr].strip(), sp
                        )
                res_auth_in_run.append(rs_map)
            for con in tmp.connections:
                if con.type.name not in ("Covale", "Disulf"):
                    continue
                try:
                    c1n, c2n = con.partner1.chain_name, con.partner2.chain_name
                    i1 = (
                        str(con.partner1.res_id.seqid.num)
                        + str(con.partner1.res_id.seqid.icode).strip()
                    )
                    i2 = (
                        str(con.partner2.res_id.seqid.num)
                        + str(con.partner2.res_id.seqid.icode).strip()
                    )
                    s1 = subchain_map[(c1n, i1)]
                    s2 = subchain_map[(c2n, i2)]
                    k1, k2 = sub_to_run[s1], sub_to_run[s2]
                    sp1 = res_auth_in_run[k1][i1]
                    sp2 = res_auth_in_run[k2][i2]
                    n1 = con.partner1.atom_name.upper()
                    n2 = con.partner2.atom_name.upper()
                    a1 = next(
                        i
                        for i, nm in enumerate(ref_atoms[run_info[k1][2][sp1]])
                        if nm.upper() == n1
                    )
                    a2 = next(
                        i
                        for i, nm in enumerate(ref_atoms[run_info[k2][2][sp2]])
                        if nm.upper() == n2
                    )
                except (KeyError, StopIteration):
                    continue
                r1 = run_info[k1]
                r2 = run_info[k2]
                res1 = r1[6] + sp1
                res2 = r2[6] + sp2
                at1 = r1[4] + int(r1[5][sp1]) + a1
                at2 = r2[4] + int(r2[5][sp2]) + a2
                bonds.append((k1, k2, res1, res2, at1, at2, cov_type))
                if s1 == s2 and (
                    (sp1 == 0 and sp2 == len(r1[2]) - 1)
                    or (sp1 == len(r1[2]) - 1 and sp2 == 0)
                ):
                    nm1 = ref_atoms[r1[2][sp1]][a1]
                    nm2 = ref_atoms[r2[2][sp2]][a2]
                    if nm1 == "SG" and nm2 == "SG":
                        continue
                    chain_rows[k1][9] = len(r1[2])
        # ---- assemble the arrays
        A, B, R, C = mod.Atom, mod.Bond, mod.Residue, mod.Chain
        co_all = np.concatenate(coords_parts)
        N = len(co_all)
        atoms = np.zeros(N, dtype=A)
        atoms["name"] = np.concatenate(name_parts)
        atoms["coords"] = co_all.astype(np.float32)
        atoms["is_present"] = np.concatenate(pres_parts)
        atoms["bfactor"] = np.concatenate(b_parts)
        atoms["plddt"] = 1.0
        cols = list(zip(*res_rows, strict=True))
        residues = np.zeros(sum(len(c) for c in cols[0]), dtype=R)
        residues["name"] = np.concatenate(cols[0])
        residues["res_type"] = np.concatenate(cols[1])
        residues["res_idx"] = np.concatenate(cols[2])
        residues["atom_idx"] = np.concatenate(cols[3])
        residues["atom_num"] = np.concatenate(cols[4])
        residues["atom_center"] = np.concatenate(cols[5])
        residues["atom_disto"] = np.concatenate(cols[6])
        residues["is_standard"] = True
        residues["is_present"] = np.concatenate(cols[7])
        chains = np.array([tuple(c) for c in chain_rows], dtype=C)
        bonds_arr = np.array(bonds, dtype=B)
        mask = np.ones(len(chain_rows), dtype=bool)
        ensemble = np.array([(0, N)], dtype=mod.Ensemble)
        coords = np.zeros(N, dtype=mod.Coords)
        coords["coords"] = co_all.astype(np.float32)
        interfaces = np.array([], dtype=mod.Interface)
        deposit, release, revision = mod.get_dates(block)
        temperature, ph = mod.get_experiment_conditions(block)
        info = mod.StructureInfo(
            deposited=deposit,
            revised=revision,
            released=release,
            resolution=mod.get_resolution(block),
            method=mod.get_method(block),
            num_chains=len(chains),
            num_interfaces=len(interfaces),
            temperature=temperature,
            pH=ph,
        )
        data = mod.Structure(
            atoms=atoms,
            bonds=bonds_arr,
            residues=residues,
            chains=chains,
            interfaces=interfaces,
            mask=mask,
            ensemble=ensemble,
            coords=coords,
        )
        return mod.ParsedStructure(data=data, info=info, sequences=sequences)

    mod.mmcif_from_block = fast
    _ = data_mod
