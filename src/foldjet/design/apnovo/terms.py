"""The weights' terms of use: shown on every run, and a run refuses to start without ``--accept-apn-terms`` on that command line.

No environment variable, file or remembered answer accepts for the user.
"""

from __future__ import annotations

import sys

TERMS_URL = "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_TERMS_OF_USE.md"
POLICY_URL = "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md"
FLAG = "--accept-apn-terms"

TERMS_NOTICE = f"""\
AlphaProtein Novo -- generator parameters, terms of use (summary; the full text governs)
  {TERMS_URL}
  {POLICY_URL}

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

By passing {FLAG} you state that YOU have read these terms and are entitled to
accept them. FoldJet never accepts them for you.
"""


class TermsNotAccepted(RuntimeError):
    """The terms were shown and the flag was not given."""


def check_acknowledged(accepted: bool, *, stream=None) -> None:  # noqa: ANN001
    """Print the notice, then refuse unless the flag was typed on this command."""
    out = stream if stream is not None else sys.stderr
    out.write(TERMS_NOTICE)
    out.flush()
    if not accepted:
        message = f"AlphaProtein Novo's terms are shown above and have not been accepted: read them, and if they apply to you rerun with {FLAG}."
        raise TermsNotAccepted(message)
