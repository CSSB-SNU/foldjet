"""Hatchling build hook: the wheel is a platform wheel that carries the prebuilt native libraries.

* Wheel target only (the sdist ships the C++ sources, never the ``.so``).
* ``src/foldjet/data/structure/_native/MANIFEST.json`` and every library it lists must exist and match their
  sha256, else the build stops: a wheel without the native libraries would fail at the first read_cif.
* ``FOLDJET_BUILD_NATIVE=1``: run ``_native/build.sh`` first (needs g++ >= 12; use inside a CPU job).
* Wheel tag ``py3-none-<platform>``; the platform is ``linux_x86_64`` unless ``FOLDJET_WHEEL_PLAT`` is set
  (``manylinux_2_28_x86_64`` for the container build, see tools/build_native_wheels.sh).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

NATIVE = Path("src/foldjet/data/structure/_native")


class NativeBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel":
            return
        root = Path(self.root)
        native = root / NATIVE
        if os.environ.get("FOLDJET_BUILD_NATIVE") == "1":
            subprocess.run(["bash", str(native / "build.sh")], check=True, cwd=root)
        manifest = native / "MANIFEST.json"
        if not manifest.exists():
            raise RuntimeError(
                f"{manifest} is missing: build the native libraries first (bash {NATIVE}/build.sh in a CPU job) "
                "or set FOLDJET_BUILD_NATIVE=1; a wheel without them cannot read a CIF"
            )
        entries = json.loads(manifest.read_text())["libraries"]
        levels = {e["level"] for e in entries}
        if "x86-64" not in levels:
            raise RuntimeError("MANIFEST.json has no baseline x86-64 build")
        for e in entries:
            path = native / e["file"]
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != e["sha256"]:
                raise RuntimeError(f"{path} is missing or differs from MANIFEST.json; rebuild with build.sh")
        build_data["pure_python"] = False
        build_data["infer_tag"] = False
        build_data["tag"] = "py3-none-" + os.environ.get("FOLDJET_WHEEL_PLAT", "linux_x86_64")
