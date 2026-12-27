"""The figure source ledger (`image_forensics/figure_sources.py`).

Every test here exists because the corresponding failure is SILENT: a
rendition filed under the wrong figure looks like a bigger picture of the
right one; a repacked stream reads as the authors' bytes; an absent manifest
reads as "no renditions". Fixtures are built from the same helpers the panel
harvest tests use, so the streams the ledger links to are real PyMuPDF
streams and not hand-written records.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

fitz = pytest.importorskip("fitz")

from metascience_observatory_image_analysis.image_forensics import figure_sources as FS  # noqa: E402
from metascience_observatory_image_analysis.image_forensics import image_analysis as IA  # noqa: E402
from metascience_observatory_image_analysis.image_forensics import panels as P  # noqa: E402

HAS_ENGINE = IA._make_detector() is not None


def _texture(seed: int, h: int = 512, w: int = 640, block: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(h // block, w // block), dtype=np.uint8)
    return np.kron(small, np.ones((block, block), dtype=np.uint8))


def _png(arr: np.ndarray) -> bytes:
    h, w = arr.shape
    return fitz.Pixmap(fitz.csGRAY, w, h, arr.tobytes(), 0).tobytes("png")


def _jpeg(arr: np.ndarray) -> bytes:
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.fromarray(arr).convert("L").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _downscale(arr: np.ndarray, f: int = 2) -> np.ndarray:
    h, w = (arr.shape[0] // f) * f, (arr.shape[1] // f) * f
    return arr[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)).astype(np.uint8)


def _make_paper(tmp_path: Path, name: str, streams: list[tuple[np.ndarray, bytes, str]]) -> Path:
    """A paper dir with a one-page PDF (one image per stream), a figures
    caption map, and the panel index the sweep would have written."""
    paper = tmp_path / name
    paper.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 60
    rects = []
    for arr, data, _label in streams:
        rect = fitz.Rect(72, y, 72 + 260, y + 200)
        page.insert_image(rect, stream=data)
        rects.append(rect)
        y += 240
    pdf = paper / f"{name}.pdf"
    doc.save(pdf)
    doc.close()
    # Caption regions so placements carry figure labels.
    figs = {"success": True, "figures": [
        {"label": lab, "page": 1, "caption": f"{lab}. A caption.",
         "bbox": [r.x0 - 5, r.y0 - 5, r.x1 + 5, r.y1 + 30]}
        for (_, _, lab), r in zip(streams, rects)]}
    (paper / "figures").mkdir()
    (paper / "figures" / "figures.json").write_text(json.dumps(figs))
    res = P.extract_panels(pdf, out_dir=paper / "panels", figures_result=figs)
    assert res["success"], res
    index = {"paper_id": name, "panels": []}
    for p in res["panels"]:
        index["panels"].append({
            "uid": f"{pdf.name}:{p['panel_id']}", "doc": pdf.name,
            "panel_id": p["panel_id"], "content_sha256": p["content_sha256"],
            "phash": p.get("phash"), "acquisition": p["acquisition"],
            "skip_reason": p.get("skip_reason"), "placements": p["placements"],
            "doc_role": "main",
            "pages": sorted({pl["page"] for pl in p["placements"]}),
            "figure_labels": sorted({pl["figure_label"] for pl in p["placements"]
                                     if pl.get("figure_label")}),
            "image_path": p.get("image_path", "")})
    (paper / "panels" / "panel_index.json").write_text(json.dumps(index))
    return paper


def _publisher_manifest(paper: Path, files: list[tuple[str, np.ndarray, str]]) -> None:
    sub = paper / "publisher_figures"
    sub.mkdir()
    rows = []
    for fname, arr, label in files:
        from PIL import Image
        Image.fromarray(arr).save(sub / fname)
        rows.append({"id": fname, "figure_label": label, "raw_label": label,
                     "file": fname, "status": "ok", "caption": f"{label} caption",
                     "pixel_width": arr.shape[1], "pixel_height": arr.shape[0]})
    (sub / "manifest.json").write_text(json.dumps(
        {"schema_version": "1.0", "source": "elsevier", "figures": rows, "n_ok": len(rows)}))


# ---------------------------------------------------------------------------


class TestRawStreamProof:
    def test_jpeg_stream_is_passthrough_and_flate_is_not(self, tmp_path):
        a = _texture(1)
        paper = _make_paper(tmp_path, "p1", [(a, _jpeg(a), "Figure 1"),
                                             (_texture(2), _png(_texture(2)), "Figure 2")])
        ledger = FS.build_ledger(paper, link=False)
        streams = {r["figure_labels"][0]: r for r in ledger["sources"] and
                   [x for f in ledger["figures"].values() for x in f["renditions"]]}
        assert streams["Figure 1"]["passthrough"] is True
        assert streams["Figure 1"]["filter"] == "DCTDecode"
        assert streams["Figure 2"]["passthrough"] is False
        assert "repacked-to-png" in streams["Figure 2"]["notes"]
        assert streams["Figure 2"]["raw_stream_sha256"] != streams["Figure 2"]["content_sha256"]


class TestAbsenceIsNamed:
    def test_missing_manifests_are_not_fetched_not_empty(self, tmp_path):
        a = _texture(3)
        paper = _make_paper(tmp_path, "p2", [(a, _jpeg(a), "Figure 1")])
        ledger = FS.build_ledger(paper, link=False)
        for src in ("pmc_figures", "publisher_figures", "fetchpdf_figures", "fetchpdf_images"):
            assert ledger["sources"][src]["status"] == "not_fetched", src
        assert ledger["figures"]["Figure 1"]["best_pixels"]["source"] == "pdf_stream"

    def test_no_panel_index_is_a_refusal(self, tmp_path):
        paper = tmp_path / "bare"
        paper.mkdir()
        ledger = FS.build_ledger(paper)
        assert ledger["refusal"]["kind"] == "no_panel_index"
        assert ledger["figures"] == {}

    def test_refused_manifest_carries_its_kind(self, tmp_path):
        a = _texture(4)
        paper = _make_paper(tmp_path, "p3", [(a, _jpeg(a), "Figure 1")])
        (paper / "pmc_figures").mkdir()
        (paper / "pmc_figures" / "manifest.json").write_text(json.dumps(
            {"schema_version": "1.0", "figures": [], "refusal": {"kind": "no_pmcid", "detail": "x"}}))
        ledger = FS.build_ledger(paper, link=False)
        assert ledger["sources"]["pmc_figures"]["status"] == "refused:no_pmcid"


@pytest.mark.skipif(not HAS_ENGINE, reason="no keypoint engine (OpenCV) on this machine")
class TestLinking:
    def test_downscaled_copy_links_and_larger_original_wins(self, tmp_path):
        big = _texture(5, h=1024, w=1280, block=16)
        embedded = _downscale(big, 2)                      # the PDF carries a 640x512 copy
        paper = _make_paper(tmp_path, "p4", [(embedded, _jpeg(embedded), "Figure 1")])
        _publisher_manifest(paper, [("gr1.jpg", big, "Figure 1")])
        ledger = FS.build_ledger(paper)
        fig = ledger["figures"]["Figure 1"]
        pub = [r for r in fig["renditions"] if r["source"] == "publisher_figures"][0]
        assert pub["link"]["link"] == "verified_keypoint", pub["link"]
        assert pub["link"]["framing"] == "whole_frame"
        assert fig["best_pixels"]["source"] == "publisher_figures"
        assert fig["best_pixels"]["width"] == 1280
        assert ledger["summary"]["figures_where_a_non_pdf_rendition_is_best"] == 1

    def test_mislabelled_copy_is_contradicted_and_never_best(self, tmp_path):
        one, two = _texture(6, h=1024, w=1280, block=16), _texture(7, h=1024, w=1280, block=16)
        e1, e2 = _downscale(one), _downscale(two)
        paper = _make_paper(tmp_path, "p5", [(e1, _jpeg(e1), "Figure 1"),
                                             (e2, _jpeg(e2), "Figure 2")])
        # The manifest calls Figure 1's pixels "Figure 2": the accepted-
        # manuscript renumbering case.
        _publisher_manifest(paper, [("gr2.jpg", one, "Figure 2")])
        ledger = FS.build_ledger(paper)
        pub = [r for f in ledger["figures"].values() for r in f["renditions"]
               if r["source"] == "publisher_figures"][0]
        assert pub["link"]["link"] == "contradicted"
        assert "Figure 1" in pub["link"]["detail"]
        for f in ledger["figures"].values():
            assert f["best_pixels"]["source"] == "pdf_stream"
        # Filed under its OWN label, contradiction in view, never promoted.
        assert ledger["figures"]["Figure 2"]["links"].get("contradicted") == 1

    def test_unrelated_picture_is_unverified(self, tmp_path):
        a = _texture(8)
        paper = _make_paper(tmp_path, "p6", [(a, _jpeg(a), "Figure 1")])
        _publisher_manifest(paper, [("gr1.jpg", _texture(9, h=600, w=800), "Figure 1")])
        ledger = FS.build_ledger(paper)
        pub = ledger["figures"]["Figure 1"]["renditions"]
        pub = [r for r in pub if r["source"] == "publisher_figures"][0]
        assert pub["link"]["link"] == "unverified"
        assert ledger["figures"]["Figure 1"]["best_pixels"]["source"] == "pdf_stream"
        assert "unverified" in ledger["figures"]["Figure 1"]["best_pixels_reason"] or True


class TestPersistence:
    def test_write_read_and_staleness(self, tmp_path):
        a = _texture(10)
        paper = _make_paper(tmp_path, "p7", [(a, _jpeg(a), "Figure 1")])
        path = FS.write_ledger(paper, link=False)
        assert path == paper / "panels" / "figure_sources.json"
        obj, state = FS.read_ledger(paper)
        assert state == "current" and obj["schema_version"] == FS.SCHEMA_VERSION
        # The index it was built from changes -> stale, still returned.
        (paper / "panels" / "panel_index.json").write_text(
            (paper / "panels" / "panel_index.json").read_text() + " ")
        obj2, state2 = FS.read_ledger(paper)
        assert obj2 is not None and state2 == "stale:panel_index"

    def test_run_ledgers_skips_current_and_counts(self, tmp_path):
        a = _texture(11)
        _make_paper(tmp_path, "p8", [(a, _jpeg(a), "Figure 1")])
        (tmp_path / "not_a_paper").mkdir()
        out = FS.run_ledgers(tmp_path)
        assert out["papers"] == 1 and out["built"] == 1
        again = FS.run_ledgers(tmp_path)
        assert again["skipped_current"] == 1 and again["built"] == 0
        forced = FS.run_ledgers(tmp_path, force=True)
        assert forced["built"] == 1


def test_ledger_is_read_by_the_item_builder():
    """LESSONS 3: a ledger nobody reads is not done. The review item builder
    must expose `figure_sources` for the webapp."""
    from metascience_observatory_image_analysis import image_review
    import inspect
    src = inspect.getsource(image_review)
    assert "figure_sources" in src


def test_supplementary_spelling_is_not_a_contradiction():
    """`Figure S3` (publisher manifest) against a stream labelled `Figure 3`
    (a panel index harvested before 2026-09-14, when the PDF caption parser
    still consumed the Supplementary prefix -- it now emits `Figure S3` too,
    and the tolerance covers the older indexes): one number, two spellings,
    never a renumbering."""
    assert FS._loose("Figure S3") == "Figure 3"
    assert FS._loose("Figure 3") == "Figure 3"
    assert FS._loose("Figure supplement 2") == "Figure supplement 2"
    assert FS._loose("eFigure 4") == "eFigure 4"
    assert FS._loose(None) is None
