"""Which structures the ORIGINAL LigandMPNN parser accepts: ``python lig_ok.py SET_DIR OUT_LIST``.

Upstream's ``parse_PDB`` raises (IndexError in ``get_aligned_coordinates``) on some files, and its multi-structure mode
stops at the first one. The comparison against the original runs on the files it accepts; this writes them in sorted order.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__import__("os").environ["LIGMPNN"])))
import data_utils  # noqa: E402

ok, bad = [], []
for f in sorted(Path(sys.argv[1]).glob("*.pdb")):
    try:
        data_utils.parse_PDB(str(f), device="cpu", chains=[], parse_all_atoms=False)
        ok.append(str(f))
    except Exception:  # noqa: BLE001
        bad.append(f.name)
Path(sys.argv[2]).write_text("\n".join(ok) + "\n")
print(f"{len(ok)} accepted, {len(bad)} refused by upstream parse_PDB: {' '.join(bad)}")
