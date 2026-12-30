"""The one weights-terms registry and gate of the design models."""

from __future__ import annotations

import io

import pytest

from foldjet.models.design.shared import terms


def test_every_model_of_the_registry_prints_a_notice_naming_itself():
    assert set(terms.REGISTRY) == {"af2", "apnovo", "esm3", "esmif1", "genie3"}
    for name, entry in terms.REGISTRY.items():
        text = terms.notice(name)
        assert entry.title in text
        assert (terms.FLAG in text) == entry.accept_required


def test_a_restricted_model_refuses_without_the_one_flag(tmp_path):
    for name in ("apnovo", "esm3"):
        stream = io.StringIO()
        with pytest.raises(terms.TermsNotAccepted, match="--accept-terms"):
            terms.require(name, accepted=False, weights=tmp_path, stream=stream)
        assert stream.getvalue().startswith(terms.REGISTRY[name].title)
        terms.require(name, accepted=True, weights=tmp_path, stream=io.StringIO())


def test_an_open_licence_only_prints(tmp_path):
    stream = io.StringIO()
    terms.require("esmif1", accepted=False, weights=tmp_path, stream=stream)
    assert "MIT" in stream.getvalue()


def test_the_alphafold_parameters_print_their_non_commercial_terms(tmp_path):
    """BindCraft and BindCraft2 load them; the licence is printed, not gated."""
    stream = io.StringIO()
    terms.require("af2", accepted=True, weights=tmp_path, stream=stream)
    text = stream.getvalue()
    assert "CC BY-NC-SA" in text
    assert terms.FLAG not in text


def test_the_notice_is_the_only_thing_consulted(monkeypatch, tmp_path):
    """No environment variable, file or earlier answer accepts for the user."""
    monkeypatch.setenv("FOLDJET_ACCEPT_TERMS", "1")
    (tmp_path / "ACCEPTED").write_text("yes")
    with pytest.raises(terms.TermsNotAccepted):
        terms.require("esm3", accepted=False, weights=tmp_path, stream=io.StringIO())


def test_once_prints_a_model_only_once_per_process():
    first, second = io.StringIO(), io.StringIO()
    terms.require("esmif1", accepted=True, stream=first, once=True)
    terms.require("esmif1", accepted=True, stream=second, once=True)
    assert first.getvalue()
    assert not second.getvalue()
