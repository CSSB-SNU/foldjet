"""Settings of a measurement run as a FoldJet config file (``FOLDJET_CONFIG``), not as ``FOLDJET_*`` variables.

FoldJet reads no behaviour-changing environment variable: its settings come from the config file, the CLI and the API
(``foldjet.config``). A kit that starts a FoldJet process writes the settings it wants into a TOML file and hands the
process the bootstrap variable ``FOLDJET_CONFIG``::

    env.update(fjconf.env({"design.hallucination.timings": True, "paths.checkpoint_dir": CK}))

Keys are dotted config fields (``docs/guides/CONFIG.md``); values are bool / int / float / str / Path / list of str.
Only the standard library is used (kits run before FoldJet is importable).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    return json.dumps(str(v))


def toml_text(settings: dict[str, Any]) -> str:
    """The TOML text of ``{"design.pxdesign.ahead": 2, ...}``."""
    tables: dict[str, list[str]] = {}
    for key, value in settings.items():
        table, _, name = key.rpartition(".")
        tables.setdefault(table, []).append(f"{name} = {_value(value)}")
    out = []
    for table in sorted(tables):
        out += [f"[{table}]", *tables[table], ""]
    return "\n".join(out)


def env(settings: dict[str, Any]) -> dict[str, str]:
    """``{"FOLDJET_CONFIG": path}`` of a config file holding ``settings`` (``{}`` when there are none)."""
    if not settings:
        return {}
    text = toml_text(settings)
    name = hashlib.sha1(text.encode()).hexdigest()[:12]  # noqa: S324 -- a file name
    path = Path(tempfile.gettempdir()) / f"fjconf-{os.getuid()}-{name}.toml"
    path.write_text(text, encoding="utf-8")
    return {"FOLDJET_CONFIG": str(path)}
