"""The weights' terms of use of every design model, in one registry, with one gate.

A model whose weights restrict their use (:data:`REGISTRY` entry with ``accept_required``) prints its notice on every run that
loads them and refuses to start unless :data:`FLAG` was typed on that very command line. A model whose weights are plain
open-source (ESM-IF1, MIT) prints its notice and goes ahead.

No environment variable, file or remembered answer ever accepts for the user, and FoldJet never ships, downloads or copies
any weights: ``--weights`` / ``--checkpoint`` is the user's own copy.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

__all__ = ["FLAG", "REGISTRY", "Terms", "TermsNotAccepted", "notice", "require", "show"]

#: The one flag of the convention. A model's older spelling stays as a hidden alias of this flag on its command.
FLAG = "--accept-terms"


class TermsNotAccepted(RuntimeError):
    """The notice was shown and :data:`FLAG` was not given."""


@dataclass(frozen=True)
class Terms:
    """One model's weights terms: what is printed, and whether a run needs the flag."""

    model: str
    title: str
    text: str
    accept_required: bool
    #: Printed after ``text``: the licence text the user downloaded beside the weights, if any.
    show_licence_beside_weights: bool = False


_APNOVO_TERMS_URL = "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_TERMS_OF_USE.md"
_APNOVO_POLICY_URL = "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md"
_ESM3_RELEASE = "https://huggingface.co/biohub/esm3-sm-open-v1"

_APNOVO = Terms(
    model="apnovo",
    title="AlphaProtein Novo -- generator parameters, terms of use (summary; the full text governs)",
    accept_required=True,
    text=f"""\
  {_APNOVO_TERMS_URL}
  {_APNOVO_POLICY_URL}

  * The AP Novo generator parameters and their Output are available ONLY for
    non-commercial use by, or on behalf of, non-commercial organizations
    (universities, non-profits, research institutes, educational, journalism and
    government bodies). Not for commercial activities, nor for research on behalf
    of a commercial organization.
  * You must not publish or share the parameters (sharing inside your own
    organization is allowed). FoldJet does not ship, download or copy them: the
    file you point --weights at is your own copy, obtained from Google.
  * You must not use Output to train, fine-tune or distill models for de novo
    protein/enzyme design, structure generation or sequence design.
  * Output stays subject to the AP Novo Output Terms of Use.
  * Folding the designs with AlphaFold 3 uses AlphaFold 3's own parameters, under
    their own, separate terms.
""",
)

_ESM3 = Terms(
    model="esm3",
    title="ESM3 open small (esm3-sm-open-v1) -- terms of use of the weights",
    accept_required=True,
    show_licence_beside_weights=True,
    text=f"""\
FoldJet does not include or redistribute these weights; you downloaded them yourself from
  {_ESM3_RELEASE}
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
""",
)

_ESMIF1 = Terms(
    model="esmif1",
    title="ESM-IF1 (esm_if1_gvp4_t16_142M_UR50) -- licence of the weights (MIT)",
    accept_required=False,
    text="""\
Hsu et al., 'Learning inverse folding from millions of predicted structures', ICML 2022. Code and weights are
Meta Platforms, Inc.'s (facebookresearch/esm, MIT licence, Copyright (c) Meta Platforms, Inc. and affiliates),
downloaded by you from https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt; foldjet does
not redistribute them. Read the licence and the Meta Open Source terms (https://opensource.fb.com/legal/terms/)
before use; cite Hsu et al. 2022.
""",
)

_GENIE3 = Terms(
    model="genie3",
    title="Genie 3 / Genie 2 (yeqinglin/genie3) -- licence of the code and weights (Apache-2.0)",
    accept_required=False,
    text="""\
Lin et al., 'Fast and Ultra-Capable Protein Design: Advancing the Frontier Through Atomistic SE(3)-Equivariance with Genie 3' (bioRxiv 2026,
doi 10.64898/2026.05.01.722168; Genie 2: arXiv 2405.15489). Code (github.com/aqlaboratory/genie3) and weights (huggingface.co/yeqinglin/genie3,
license tag apache-2.0) are the AlQuraishi Laboratory's, Apache-2.0 (Copyright 2021 AlQuraishi Laboratory / DeepMind Technologies, in the modules
adapted from OpenFold). FoldJet does not ship or download the weights: the file you point --weights at is your own copy. Read the licence before
use; cite Lin et al.
""",
)

_AF2 = Terms(
    model="af2",
    title="AlphaFold-Multimer v3 parameters -- licence of the weights (CC BY-NC-SA 4.0)",
    accept_required=False,
    text="""\
The design paths that fold with AlphaFold2-Multimer (BindCraft, BindCraft2, and anything else on
`foldjet.models.design.models.af2`) run the released `params_model_*_multimer_v3.npz` of Google DeepMind, which
FoldJet neither ships nor downloads: the file you point --weights at is your own copy, obtained from
  https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
and governed by the AlphaFold parameters licence, CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/): NON-COMMERCIAL use only, attribution, and the
same licence on anything derived from them. Read it yourself before you use them; FoldJet accepts no
terms on your behalf. The code of AlphaFold is Apache-2.0 and is not what this notice is about.
""",
)

#: model name (as the command line spells it) -> its weights terms.
REGISTRY: dict[str, Terms] = {
    terms.model: terms for terms in (_AF2, _APNOVO, _ESM3, _ESMIF1, _GENIE3)
}

_SHOWN: set[str] = set()


def _licence_beside(weights: Path) -> str | None:
    """Return the licence text the user downloaded with the weights (``README.md`` / ``LICENSE``), if there is one."""
    for name in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"):
        path = weights / name
        if path.is_file():
            return f"--- {path} ---\n{path.read_text(errors='replace')[:6000]}\n"
    return None


def notice(model: str) -> str:
    """Return the notice of ``model`` as it is printed (without any licence file found beside the weights)."""
    terms = REGISTRY[model]
    tail = (
        f"\nBy passing {FLAG} you state that YOU have read these terms and are entitled to\naccept them. FoldJet never accepts them for you.\n"
        if terms.accept_required
        else ""
    )
    return f"{terms.title}\n{'=' * len(terms.title)}\n{terms.text}{tail}"


def show(
    model: str,
    *,
    weights: Path | None = None,
    stream: TextIO | None = None,
    once: bool = False,
) -> None:
    """Print ``model``'s notice (and, where the registry says so, the licence file beside ``weights``)."""
    if once:  # a model that loads several checkpoints in one process (ESM-IF1) prints its notice once
        if model in _SHOWN:
            return
        _SHOWN.add(model)
    out = stream or sys.stderr
    out.write(notice(model))
    if REGISTRY[model].show_licence_beside_weights:
        found = _licence_beside(Path(weights)) if weights is not None else None
        out.write(
            found
            or f"(no README.md / LICENSE file in {weights}: nothing of the release's own text to show)\n"
        )
    out.flush()


def require(
    model: str,
    *,
    accepted: bool,
    weights: Path | None = None,
    stream: TextIO | None = None,
    once: bool = False,
) -> None:
    """Show the notice, then refuse unless this very command line accepted terms that need accepting.

    ``accepted`` is the value of :data:`FLAG` on the command that is running; nothing else is ever consulted.
    """
    show(model, weights=weights, stream=stream, once=once)
    if REGISTRY[model].accept_required and not accepted:
        message = f"{REGISTRY[model].title.split(' -- ')[0]}: the terms above have not been accepted; read them, and if they apply to you rerun with {FLAG}."
        raise TermsNotAccepted(message)
