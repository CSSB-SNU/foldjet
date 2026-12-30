"""CPU-side output work of the batch worker (`foldjet.runtime.batch.worker` with fb_layout.py) (CIF chain renaming + writing), kept in a module of its own for the writer processes."""

import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx


def rename_chains(cif: str, new_names: list[str]) -> str:
    """The k-th chain of the prediction (in order of appearance) gets FoldBench's k-th chain id in every place the CIF carries one."""
    f = pdbx.CIFFile.read(io.StringIO(cif))
    block = f.block
    atom = block["atom_site"]
    old = []
    for c in atom["label_asym_id"].as_array():
        if c not in old:
            old.append(c)
    if len(old) != len(new_names):
        raise ValueError(
            f"the prediction has {len(old)} chains, the input {len(new_names)}"
        )
    mapping = dict(zip(old, new_names, strict=True))
    for col in ("label_asym_id", "auth_asym_id"):
        atom[col] = pdbx.CIFColumn(np.array([mapping[c] for c in atom[col].as_array()]))
    # Every other chain-id column of every category (struct_asym.id, *_scheme asym_id / pdb_strand_id, entity_poly.pdbx_strand_id,
    # struct_conn ptnr*_asym_id, ...): a column left with the old ids (pdbx_poly_seq_scheme was) makes the file unreadable for
    # AlphaFold3's own parser (alphafold3.structure.from_mmcif: "Lookup for the following atom from the _atom_site table failed").
    targets = [("struct_asym", "id")] + [
        (cat_name, col)
        for cat_name in block
        if cat_name != "atom_site"
        for col in block[cat_name]
        if col.endswith(("asym_id", "strand_id"))
    ]
    for cat, col in targets:
        if cat in block and col in block[cat]:
            vals = block[cat][col].as_array()
            block[cat][col] = pdbx.CIFColumn(
                np.array(
                    [
                        ",".join(mapping.get(x, x) for x in str(v).split(","))
                        for v in vals
                    ]
                )
            )
    buf = io.StringIO()
    f.write(buf)
    return buf.getvalue()


RANKING_HEADER = "seed,sample,ranking_score,ptm_iptm,ptm,iptm,fraction_disordered,has_clash,af3_ranking_error"


def write_seed(
    d: str,
    t: str,
    s: int,
    cifs: list[str],
    scores: list[float],
    new_names: list[str],
    ptm: list[float] | None = None,
    iptm: list[float] | None = None,
) -> list[tuple]:
    """Rename + write every sample CIF of one trunk_seed; returns its ranking.csv rows (RANKING_HEADER).

    With ``ptm`` given, ranking_score is AlphaFold3's (foldjet.runtime.eval.ranking, on the CIF as FoldJet wrote it, before renaming):
    ptm_iptm + 0.5 fraction_disordered - 100 has_clash; a sample it cannot rank keeps ptm_iptm and records the error.
    Without ``ptm`` (model without a pTM head) ranking_score = ptm_iptm = the caller's score.
    """
    if ptm is not None:
        from foldjet.runtime.eval.ranking import rank_samples

        terms, _ = rank_samples(cifs, ptm, iptm)
    rows = []
    for k, cif in enumerate(cifs):
        Path(d, f"{t}_seed{s}_sample{k}_pred.cif").write_text(
            rename_chains(cif, new_names)
        )
        if ptm is None:
            rows.append((s, k, scores[k], scores[k], "", "", "", "", ""))
            continue
        r = terms[k]
        ip = "" if iptm is None or r.get("iptm", 1) is None else f"{iptm[k]:.6f}"
        if "error" in r:
            rows.append(
                (
                    s,
                    k,
                    scores[k],
                    scores[k],
                    f"{ptm[k]:.6f}",
                    ip,
                    "",
                    "",
                    r["error"].replace(",", ";").replace("\n", " "),
                )
            )
        else:
            rows.append(
                (
                    s,
                    k,
                    r["ranking_score"],
                    scores[k],
                    f"{ptm[k]:.6f}",
                    ip,
                    f"{r['fraction_disordered']:.6f}",
                    int(r["has_clash"]),
                    "",
                )
            )
    return rows


def to_foldjet_ids(cif: str) -> tuple[str, list[str]]:
    """Undo the FoldBench chain renaming of a saved sample: (CIF with FoldJet's chain ids, the FoldBench names in order)."""
    from foldjet.data.featurise.structure import int_id_to_str_id

    f = pdbx.CIFFile.read(io.StringIO(cif))
    block = f.block
    new = []
    for c in block["atom_site"]["label_asym_id"].as_array():
        if c not in new:
            new.append(str(c))
    back = {n: int_id_to_str_id(k + 1) for k, n in enumerate(new)}
    # The old writer renamed atom_site but only some of the per-entity tables (e.g. pdbx_poly_seq_scheme kept FoldJet's ids, so a value can
    # name a different chain there). Those tables are rebuilt from atom_site instead: within each entity, the k-th distinct id met in the
    # table is the entity's k-th chain in atom_site order.
    a = block["atom_site"]
    by_entity: dict[str, list[str]] = defaultdict(list)
    for c, e in zip(
        a["label_asym_id"].as_array(), a["label_entity_id"].as_array(), strict=True
    ):
        if str(c) not in by_entity[str(e)]:
            by_entity[str(e)].append(str(c))
    per_entity = {
        "struct_asym": ("entity_id", ["id"]),
        "pdbx_poly_seq_scheme": ("entity_id", ["asym_id", "pdb_strand_id"]),
        "pdbx_nonpoly_scheme": ("entity_id", ["asym_id", "pdb_strand_id"]),
        "pdbx_branch_scheme": ("entity_id", ["asym_id", "pdb_asym_id"]),
    }
    for cat_name, (ecol, cols) in per_entity.items():
        if cat_name not in block:
            continue
        cat = block[cat_name]
        ents = [str(e) for e in cat[ecol].as_array()]
        for col in cols:
            if col not in cat:
                continue
            seen: dict[str, list[str]] = defaultdict(list)
            out = []
            for v, e in zip(cat[col].as_array(), ents, strict=True):
                if str(v) not in seen[e]:
                    seen[e].append(str(v))
                chains = by_entity.get(e, [])
                k = seen[e].index(str(v))
                out.append(back[chains[k]] if k < len(chains) else str(v))
            cat[col] = pdbx.CIFColumn(np.array(out))
    if "entity_poly" in block:
        ep = block["entity_poly"]
        if "pdbx_strand_id" in ep:
            ep["pdbx_strand_id"] = pdbx.CIFColumn(
                np.array(
                    [
                        ",".join(back[c] for c in by_entity.get(str(e), []))
                        for e in ep["entity_id"].as_array()
                    ]
                )
            )
    for cat_name in list(block.keys()):
        if cat_name in per_entity or cat_name == "entity_poly":
            continue
        cat = block[cat_name]
        for col in list(cat.keys()):
            if col.endswith(("asym_id", "strand_id")):
                vals = cat[col].as_array()
                cat[col] = pdbx.CIFColumn(
                    np.array(
                        [
                            ",".join(back.get(x, x) for x in str(v).split(","))
                            for v in vals
                        ]
                    )
                )
    buf = io.StringIO()
    f.write(buf)
    return buf.getvalue(), new
