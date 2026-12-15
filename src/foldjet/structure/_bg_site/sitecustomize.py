"""Start-up hook for child processes (spawn): when ``FOLDJET_BG_COMPAT=1`` is in the environment, register the
native ``gemmi`` / ``biotite`` compatibility modules before anything imports upstream BoltzGen.
``FOLDJET_BG_BLOCK=1`` additionally makes an import of the real ``biotite`` / ``gemmi_ext`` fail (guard test)."""

import os

if os.environ.get("FOLDJET_BG_COMPAT") == "1":
    from foldjet.structure import bg_compat

    bg_compat.install()
    if os.environ.get("FOLDJET_BG_BLOCK") == "1":
        bg_compat.block_real_packages()
