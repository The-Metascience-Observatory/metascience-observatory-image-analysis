"""A zero figure count must say whether anyone looked.

`extract_figures` already warned about the AMBIGUOUS zero -- artwork present, no
caption found, so `n_figures: 0` is genuinely UNKNOWN. It said nothing about the
other zero: no artwork AND no caption, where the extractor did look and found
nothing. That returned `success: True, n_figures: 0, warnings: []`, and a caller
could not tell an observed zero from a failed one.

MEASURED 2026-08-18 across 165 documents of the Zotero sweep: extract_figures
explained 27 of its 38 zeros and stayed silent on 11. The silent ones are mostly
documents that legitimately carry no figures -- a Western blot protocol, a
rationality checklist, an ORI misconduct policy, the ASA statement on p-values,
a three-page commentary. That is exactly why the zero has to SAY it was
observed: the reader otherwise cannot distinguish it from the extractor failing
on a figure-rich paper.

Same fix as `tables_note` on `extract_text_with_tables` and `no_cells_examined`
on `census.summarise`. The machinery already existed here; it just did not fire
for the both-absent case.
"""
import json
import tempfile
from pathlib import Path

import pytest

from metascience_observatory_image_analysis.extraction.figures import extract_figures

RUN = Path.home() / "fmt-zotero-stress" / "run1.jsonl"


def _one(cls):
    if not RUN.is_file():
        pytest.skip("Zotero sweep records not present")
    for line in RUN.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("figures") == cls:
            pdf = RUN.parent / r["key"] / "paper.pdf"
            if pdf.is_file():
                return pdf
    pytest.skip(f"no {cls} document in the sweep records")


def _run(pdf):
    with tempfile.TemporaryDirectory() as td:
        return extract_figures(pdf, out_dir=td, render_pages=False)


class TestTheObservedZeroExplainsItself:
    def test_it_carries_a_warning(self):
        out = _run(_one("silent_empty"))
        assert out["n_figures"] == 0
        assert out["warnings"], "an observed zero with no explanation is the defect"

    def test_the_warning_says_it_looked_and_how_far(self):
        w = " ".join(_run(_one("silent_empty"))["warnings"])
        assert "Examined" in w and "page(s)" in w
        assert "OBSERVED zero" in w

    def test_it_names_the_document_kinds_that_reach_it_legitimately(self):
        """So a reader does not read the warning as a defect report."""
        w = " ".join(_run(_one("silent_empty"))["warnings"])
        assert "protocols" in w or "checklists" in w


class TestTheAmbiguousZeroIsUnchanged:
    def test_artwork_without_a_caption_still_says_UNKNOWN(self):
        """The pre-existing branch, and the more serious of the two: artwork is
        present, so `n_figures: 0` really is unknown rather than observed."""
        w = " ".join(_run(_one("honest_refusal"))["warnings"])
        assert "NO FIGURE CAPTION" in w
        assert "UNKNOWN" in w

    def test_the_two_zeros_carry_different_warnings(self):
        obs = " ".join(_run(_one("silent_empty"))["warnings"])
        amb = " ".join(_run(_one("honest_refusal"))["warnings"])
        assert obs != amb, "an observed zero and an unknown one must not read alike"


class TestASuccessfulExtractionIsNotWarnedAbout:
    def test_no_warning_when_figures_were_found(self):
        """A found figure earns no warning -- but a MuPDF format note is not one.

        `MuPDF format note:` lines are remarks about the SOURCE PDF's structure
        ("Circular dependencies! Consider page cleaning."), drained from
        `fitz.TOOLS.mupdf_warnings` and prefixed by `panels._drain_mupdf_warnings`
        so they can be told apart. They say nothing about whether OUR extraction
        succeeded, and `tools/image_analysis.py` already separates them by that
        same prefix.

        Counting them here would make a clean extraction of a slightly unusual
        PDF read as a failed one -- the paper's property reported as our state,
        which is the confusion this module exists to remove. The guard that
        matters is unchanged: an extraction that FOUND figures must not warn.
        """
        out = _run(_one("ok"))
        assert out["n_figures"] > 0
        ours = [w for w in (out["warnings"] or [])
                if not str(w).startswith("MuPDF format note:")]
        assert not ours, f"extraction warnings on a successful run: {ours}"
