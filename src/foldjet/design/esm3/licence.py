"""The terms of ESM3's weights, shown at use time. FoldJet accepts nothing on anyone's behalf.

The weights are not part of FoldJet and FoldJet does not redistribute them: a user downloads
the four ``.pth`` files of ``biohub/esm3-sm-open-v1`` into a directory of their own. What
governs them is the licence of the release they downloaded from, and that has changed:

* until May 2026 the repository was gated and its model card carried the *Cambrian
  Non-Commercial License Agreement* (non-commercial use by users at non-commercial
  organisations only; no outputs as a service; "Built with ESM" attribution);
* the model card of the repository now says MIT, and the repository is not gated.

``foldjet design esm3`` prints this notice (and the model card shipped with the weights, if
the directory has one) on every run that loads them, and runs only when the user has typed
``--i-have-read-the-esm3-terms`` in that very command. Nothing stores the answer.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

ACK_FLAG = "--i-have-read-the-esm3-terms"
RELEASE = "https://huggingface.co/biohub/esm3-sm-open-v1"

NOTICE = f"""\
ESM3 open small (esm3-sm-open-v1) -- terms of use of the weights
================================================================
FoldJet does not include or redistribute these weights; you downloaded them yourself from
  {RELEASE}
and what governs them is the licence of THAT release, which you must read yourself.

Be aware that the licence of these weights has changed over time:
  * Earlier releases carried the "Cambrian Non-Commercial License Agreement"
    (https://www.evolutionaryscale.ai/policies/cambrian-non-commercial-license-agreement):
    non-commercial use only, by users at non-commercial organisations only; no providing
    outputs as a service; attribution ("Built with ESM"; "ESM" in the names of derivatives).
  * The model card of the repository now states an MIT licence.
If the copy you hold, or the page you got it from, carries the non-commercial terms, use it for
non-commercial purposes at a non-commercial organisation only. When in doubt, ask the licensor.

Also follow the licensor's Acceptable Use Policy (https://biohub.org/acceptable-use-policy/);
the model was trained with viral and select-agent data removed, and generating such proteins
is not a use it permits.

FoldJet accepts no terms on your behalf. This run goes ahead only because the command line
says {ACK_FLAG}.
"""


def model_card(weights: Path) -> str | None:
    """The model card the user downloaded with the weights (``README.md``), if there is one."""
    for name in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"):
        path = weights / name
        if path.is_file():
            return f"--- {path} ---\n{path.read_text(errors='replace')[:6000]}\n"
    return None


def show(weights: Path, stream: TextIO | None = None) -> None:
    """Print the notice, then whatever licence text sits beside the weights."""
    stream = stream or sys.stderr
    stream.write(NOTICE)
    card = model_card(weights)
    stream.write(card if card else f"(no README.md / LICENSE file in {weights}: nothing of the release's own text to show)\n")
    stream.flush()


def require(weights: Path, acknowledged: bool, stream: TextIO | None = None) -> None:
    """Show the notice; raise ``PermissionError`` unless this very command acknowledged it."""
    show(weights, stream)
    if not acknowledged:
        message = f"the terms above were not acknowledged; read them, and run again with {ACK_FLAG} if you accept them"
        raise PermissionError(message)
