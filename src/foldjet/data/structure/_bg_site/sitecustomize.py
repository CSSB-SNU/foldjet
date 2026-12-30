"""Start-up hook for child processes (spawn): when ``FOLDJET_BG_COMPAT=1`` is in the environment, register the
native ``gemmi`` / ``biotite`` compatibility modules (and the whole-function fast paths) before anything imports
upstream BoltzGen.  ``FOLDJET_BG_BLOCK=1`` additionally makes an import of the real ``biotite`` / ``gemmi_ext`` fail.
"""

import os

if os.environ.get("FOLDJET_BG_COMPAT") == "1":
    from foldjet.data.structure import bg_compat, bg_fast

    bg_compat.install()
    bg_fast.install_hooks()
    if os.environ.get("FOLDJET_BG_BLOCK") == "1":
        bg_compat.block_real_packages()
