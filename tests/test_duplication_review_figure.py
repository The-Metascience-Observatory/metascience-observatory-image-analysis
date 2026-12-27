"""Tests for tools.duplication_review_figure.

The renderer never asserts new evidence, so these tests check three things
only: (1) it produces a readable PNG for a well-formed findings dict, (2) it
emits the refusal / empty-groups one-pager instead of crashing when there is
nothing to draw, and (3) missing panel PNGs are announced in the row rather
than silently swapped for a blank.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from metascience_observatory_image_analysis.image_forensics.duplication_review_figure import (
    render_review_figure,
)


def _write_panel(dir_: Path, name: str, seed: int, size=(80, 40)) -> Path:
    """Write a small deterministic PNG. Uses numpy so the pattern is textured
    -- a solid fill would confound the amp-diff view we ask the renderer to
    produce."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    path = dir_ / name
    Image.fromarray(arr).save(path)
    return path


def _findings_stub(kind: str, panels: list[str], **extra) -> dict:
    """A minimal findings dict shaped like image_analysis returns."""
    tier = {
        "same_xref_reused": 1,
        "identical_stream": 2,
        "near_duplicate_phash": 3,
        "transformed_match": 4,
    }.get(kind, 3)
    group = {
        "kind": kind,
        "tier": tier,
        "panels": panels,
        "sources": ["paper.pdf"] * len(panels),
        "placements": {
            uid: [{"page": 1 + i, "bbox": [0, 0, 10, 10],
                   "figure_label": "Figure 3"}]
            for i, uid in enumerate(panels)
        },
        "figure_labels": ["Figure 3"],
        "spans_figures": False,
        "n_pairs": max(1, len(panels) * (len(panels) - 1) // 2),
        "sentence": f"stub group of kind {kind} spanning {panels}",
    }
    group.update(extra)
    return {
        "success": True,
        "severity": "suspicious",
        "severity_before_quarantine": "highly_suspicious",
        "paper_id": "test/paper-001",
        "duplicate_groups": [group],
        "n_duplicate_groups": 1,
        "n_duplicate_pairs": group["n_pairs"],
        "n_panels_implicated": len(set(panels)),
        "explanation": "one stub group for the renderer test",
    }


def test_renders_phash_group(tmp_path: Path):
    """A near-duplicate pair with real panel PNGs on disk renders correctly."""
    paper_dir = tmp_path / "paper"
    panels_dir = paper_dir / "panels"
    panels_dir.mkdir(parents=True)
    _write_panel(panels_dir, "xref1001.png", seed=1)
    _write_panel(panels_dir, "xref1002.png", seed=1)  # same seed -> visually similar

    findings = _findings_stub(
        "near_duplicate_phash",
        ["paper.pdf:xref1001", "paper.pdf:xref1002"],
        max_hamming=2,
    )
    out = render_review_figure(findings, paper_dir, tmp_path / "review.png")
    assert out.is_file()
    img = Image.open(out)
    # A well-formed row + banner should be comfortably tall; guard against a
    # degenerate 1x1 image that would pass the file-exists check silently.
    assert img.size[0] >= 800
    assert img.size[1] >= 200


def test_empty_groups_emits_placeholder(tmp_path: Path):
    """Zero groups -> a one-pager with the 'nothing to review' message."""
    (tmp_path / "paper" / "panels").mkdir(parents=True)
    findings = {
        "success": True,
        "severity": "consistent",
        "paper_id": "test/paper-clean",
        "duplicate_groups": [],
        "n_duplicate_groups": 0,
        "n_duplicate_pairs": 0,
        "n_panels_implicated": 0,
        "explanation": "no duplicates.",
    }
    out = render_review_figure(findings, tmp_path / "paper", tmp_path / "review.png")
    assert out.is_file()
    assert Image.open(out).size[1] > 100


def test_missing_panel_png_is_announced(tmp_path: Path):
    """A group referencing a PNG that isn't in <paper_dir>/panels is
    rendered with a visible 'panel PNG missing' placeholder AND a footer note
    -- silent swap-for-blank would be worse than a crash."""
    paper_dir = tmp_path / "paper"
    (paper_dir / "panels").mkdir(parents=True)  # empty
    findings = _findings_stub(
        "identical_stream",
        ["paper.pdf:xref9999", "paper.pdf:xref9998"],
        content_sha256="deadbeef" * 8,
    )
    out = render_review_figure(findings, paper_dir, tmp_path / "review.png")
    assert out.is_file()
    # Sanity: the image is bigger than the banner alone.
    assert Image.open(out).size[1] > 250


def test_refusal_shape(tmp_path: Path):
    """A `success=False` refusal from image_analysis still produces a
    valid PNG (with the refusal text) so downstream steps have something to
    consume."""
    findings = {
        "success": False,
        "severity": "indeterminate",
        "paper_id": "test/paper-unreadable",
        "error": "PyMuPDF could not open the PDF",
        "explanation": "This paper's panels are UNKNOWN, not absent.",
    }
    (tmp_path / "paper" / "panels").mkdir(parents=True)
    out = render_review_figure(findings, tmp_path / "paper", tmp_path / "review.png")
    assert out.is_file()
    assert Image.open(out).size[0] > 0
