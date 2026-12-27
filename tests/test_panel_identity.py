"""The persisted panel-identity sidecar (`panels/panel_identity.json`).

Built once from the panel index and the PDF, keyed to both files' sha256,
consulted FIRST by `evidence.enrich_panel`, and refused by name when either
input has changed. Every claim here is checked against the live path: the
sidecar's polygon must be the polygon packet-time enrichment computes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

fitz = pytest.importorskip("fitz")

from metascience_observatory_image_analysis.image_forensics import (  # noqa: E402
    evidence as E, panel_identity as PI)


# --- fixtures (the `test_panels.py` builders, copied so this suite has no
# cross-root import) ----------------------------------------------------------


def _texture(seed: int, h: int = 128, w: int = 128, block: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(h // block, w // block), dtype=np.uint8)
    return np.kron(small, np.ones((block, block), dtype=np.uint8))


def _png(arr: np.ndarray) -> bytes:
    h, w = arr.shape
    return fitz.Pixmap(fitz.csGRAY, w, h, arr.tobytes(), 0).tobytes("png")


def _make_pdf(path: Path, pages: list, *, rotate_page: int | None = None,
              texts: list | None = None) -> Path:
    """pages: one list per page of (rect, png_bytes, insert_image kwargs).
    `texts`: (page_index, point, string) tuples; `rotate_page` rotates that
    page AFTER the images and text are placed (unrotated frame geometry)."""
    doc = fitz.open()
    for n, inserts in enumerate(pages):
        page = doc.new_page(width=612, height=792)
        for rect, stream, kw in inserts:
            page.insert_image(fitz.Rect(*rect), stream=stream, **kw)
        for pn, point, text in texts or []:
            if pn == n:
                page.insert_text(point, text, fontsize=11)
        if rotate_page == n:
            page.set_rotation(90)
    doc.save(path)
    doc.close()
    return path


def _index_for(paper: Path, pdf: Path, *, crop_of: int | None = None) -> list[dict]:
    """Records the harvest would have written: one embedded stream per
    image on page 1 with its placement, plus optionally a crop_segment of
    the first stream (top-left quarter)."""
    records = []
    with fitz.open(pdf) as doc:
        page = doc[0]
        for xref in sorted({i[0] for i in page.get_images(full=True)}):
            rect, matrix = page.get_image_rects(xref, transform=True)[0]
            stream = doc.extract_image(xref)["image"]
            records.append({
                "uid": f"{pdf.name}:xref{xref}", "doc": pdf.name, "doc_role": "main",
                "panel_id": f"xref{xref}", "acquisition": "embedded_stream",
                "content_sha256": hashlib.sha256(stream).hexdigest(),
                "occurrence_revision": 1, "crop_box": None, "parent_panel_id": None,
                "placements": [{"page": 1, "bbox": [round(v, 2) for v in rect],
                                "occurrence_id": f"occ-{xref}", "transform": list(matrix),
                                "figure_label": "Figure 1", "visible": True}],
                "pages": [1], "figure_labels": ["Figure 1"],
                "image_path": str(paper / "panels" / f"xref{xref}.png")})
    if crop_of is not None:
        parent = records[crop_of]
        records.append({
            "uid": parent["uid"] + "-seg1", "doc": pdf.name, "doc_role": "main",
            "panel_id": parent["panel_id"] + "-seg1", "acquisition": "crop_segment",
            "content_sha256": "", "crop_box": [0, 0, 64, 64],
            "parent_panel_id": parent["panel_id"], "placements": parent["placements"],
            "pages": [1], "figure_labels": ["Figure 1"], "image_path": ""})
    return records


@pytest.fixture
def paper(tmp_path):
    """Two textured images on page 1, each with its letter printed INSIDE
    its box (A at the first, B at the second), a crop of the first, and a
    second page rotated 90 degrees carrying the first image again."""
    p = tmp_path / "10.1--identity"
    (p / "panels").mkdir(parents=True)
    pdf = p / (p.name + ".pdf")
    a, b = _png(_texture(1)), _png(_texture(2))
    _make_pdf(pdf, [[((100, 100, 300, 300), a, {}), ((350, 100, 550, 300), b, {})],
                    [((100, 400, 300, 600), a, {})]],
              rotate_page=1,
              texts=[(0, (110, 120), "A"), (0, (360, 120), "B"), (1, (110, 420), "A")])
    records = _index_for(p, pdf, crop_of=0)
    # The rotated page 2 places the first stream again: record that occurrence.
    with fitz.open(pdf) as doc:
        xref = int(records[0]["panel_id"][4:])
        rect, matrix = doc[1].get_image_rects(xref, transform=True)[0]
    records[0]["placements"].append({"page": 2, "bbox": [round(v, 2) for v in rect],
                                     "occurrence_id": f"occ-{xref}-p2", "transform": list(matrix),
                                     "figure_label": "Figure 2", "visible": True})
    records[0]["pages"] = [1, 2]
    records[2]["placements"] = records[0]["placements"]
    (p / "panels/panel_index.json").write_text(json.dumps({"paper_id": p.name, "panels": records}))
    (p / "metadata.json").write_text(json.dumps({"doi": "10.1/identity"}))
    return p, records


def _panel(p: Path, rec: dict) -> dict:
    return {"paper_dir": p.name, "uid": rec["uid"], "image": None,
            "figure_label": "Figure 1",
            "placements": [{"page": pl["page"], "bbox": pl["bbox"],
                            "occurrence_id": pl["occurrence_id"],
                            "figure_label": pl["figure_label"]} for pl in rec["placements"]]}


# --- build -------------------------------------------------------------------


def test_letters_inside_each_box_are_observed_and_never_borrowed(paper):
    p, records = paper
    data = PI.build_identity(p)
    assert data["status"] == "built"
    assert data["schema_version"] == PI.SCHEMA_VERSION and len(data["code_sha"]) == 16
    first, second = data["panels"][records[0]["uid"]], data["panels"][records[1]["uid"]]
    p1 = [x for x in first["placements"] if x["page"] == 1]
    assert p1[0]["subfigure"]["status"] == "observed" and p1[0]["subfigure"]["normalized"] == "A"
    assert second["placements"][0]["subfigure"]["normalized"] == "B"
    assert first["source_identity_status"] == "verified_stream"
    assert p1[0]["bbox_kind"] == "stream_exact" and p1[0]["occurrence_id"] == f"occ-{records[0]['panel_id'][4:]}"
    assert data["built_from"]["pdf_sha256"][p.name + ".pdf"] == E.file_hash(p / (p.name + ".pdf"))
    assert data["built_from"]["panel_index_sha256"] == E.file_hash(p / "panels/panel_index.json")
    assert data["built_from"]["occurrence_revision"] == 1
    assert data["counts"]["subfigure_observed"] >= 3 and data["counts"]["panels_pdf_absent"] == 0


def test_rotated_page_keeps_unrotated_geometry_and_its_rotation(paper):
    p, records = paper
    data = PI.build_identity(p)
    p2 = [x for x in data["panels"][records[0]["uid"]]["placements"] if x["page"] == 2]
    assert len(p2) == 1 and p2[0]["page_rotation"] == 90
    assert p2[0]["coordinate_system"] == "pymupdf_unrotated_points"
    # The image sits at 100..300 x 400..600 in the UNROTATED frame.
    assert [round(v) for v in p2[0]["bbox"]] == [100, 400, 300, 600]
    assert p2[0]["subfigure"]["normalized"] == "A"


def test_crop_segment_polygon_is_the_crop_not_the_parent(paper):
    p, records = paper
    data = PI.build_identity(p)
    crop = data["panels"][records[2]["uid"]]
    assert crop["crop_box"] == [0, 0, 64, 64] and crop["parent_uid"] == records[0]["uid"]
    p1 = [x for x in crop["placements"] if x["page"] == 1][0]
    assert p1["bbox_kind"] == "crop_exact"
    # Top-left quarter of a 200x200 pt placement of a 128x128 px stream.
    assert [round(v) for v in p1["crop_bbox"]] == [100, 100, 200, 200]
    assert len(p1["polygon"]) == 4
    assert crop["source_identity_status"] == "verified_stream"


def test_sidecar_polygon_equals_packet_time_polygon(paper):
    p, records = paper
    live = {rec["uid"]: E.enrich_panel(p, _panel(p, rec)) for rec in records}
    assert all("identity_sidecar_absent" in x["identity_gaps"] for x in live.values())
    assert all("identity_source" not in pl for x in live.values() for pl in x["placements"])
    PI.write_identity(p)
    E._sidecar_state.cache_clear()
    for rec in records:
        after = E.enrich_panel(p, _panel(p, rec))
        assert not any(g.startswith("identity_sidecar") for g in after["identity_gaps"]), after["identity_gaps"]
        assert after["identity_sidecar"]["status"] == "usable"
        before = live[rec["uid"]]
        assert len(after["placements"]) == len(before["placements"])
        for x, y in zip(sorted(before["placements"], key=lambda z: z["page"]),
                        sorted(after["placements"], key=lambda z: z["page"])):
            assert y["identity_source"] == "panels/panel_identity.json"
            assert y["bbox_kind"] == x["bbox_kind"] and y["page_rotation"] == x["page_rotation"]
            assert y["subfigure"]["status"] == x["subfigure"]["status"]
            assert y["subfigure"]["normalized"] == x["subfigure"]["normalized"]
            for a, b in zip(x["polygon"], y["polygon"]):
                assert abs(a[0] - b[0]) < 0.01 and abs(a[1] - b[1]) < 0.01
            assert y["figure_label"] == x["figure_label"]
        assert after["source_identity_status"] == before["source_identity_status"] == "verified_stream"


def test_replaced_pdf_refuses_the_sidecar_by_name(paper):
    p, records = paper
    PI.write_identity(p)
    E._sidecar_state.cache_clear()
    # Same filename, different bytes: a re-fetched PDF with other pixels.
    pdf = p / (p.name + ".pdf")
    _make_pdf(pdf, [[((100, 100, 300, 300), _png(_texture(9)), {}),
                     ((350, 100, 550, 300), _png(_texture(10)), {})], []])
    E._sidecar_state.cache_clear()
    state = PI.check_identity(p, pdf.name)
    assert state["status"] == "stale" and pdf.name in state["reason"]
    out = E.enrich_panel(p, _panel(p, records[2]))
    assert "identity_sidecar_stale" in out["identity_gaps"]
    assert out["identity_sidecar"]["status"] == "stale"
    assert all("identity_source" not in pl for pl in out["placements"])
    # The live path then sees a stream that is not the retained input.
    assert out["source_identity_status"] == "mismatch"
    assert out["placements"][0]["bbox_kind"] == "parent_approximate"


def test_rewritten_index_is_a_stale_sidecar_too(paper):
    """A re-sweep rewrites the index; a crop uid may then have a different
    box. Both inputs key the sidecar (LESSONS.md #10)."""
    p, records = paper
    PI.write_identity(p)
    E._sidecar_state.cache_clear()
    path = p / "panels/panel_index.json"
    index = json.loads(path.read_text())
    index["panels"][2]["crop_box"] = [64, 64, 128, 128]
    path.write_text(json.dumps(index))
    E._sidecar_state.cache_clear()
    assert PI.check_identity(p, p.name + ".pdf")["status"] == "stale"
    out = E.enrich_panel(p, _panel(p, records[2]))
    assert "identity_sidecar_stale" in out["identity_gaps"]
    p1 = [x for x in out["placements"] if x["page"] == 1][0]
    assert [round(v) for v in p1["crop_bbox"]] == [200, 200, 300, 300]  # the NEW box, live


def test_a_panel_the_sidecar_does_not_know_is_named_not_invented(paper):
    p, records = paper
    PI.write_identity(p)
    E._sidecar_state.cache_clear()
    ghost = _panel(p, records[0])
    ghost["uid"] = records[0]["uid"] + "-seg9"
    out = E.enrich_panel(p, ghost)
    assert "identity_sidecar_no_record" in out["identity_gaps"]
    assert out["identity_sidecar"]["status"] == "no_record"


def test_absent_index_and_absent_pdf_are_named_states(tmp_path):
    p = tmp_path / "10.1--empty"
    p.mkdir()
    assert PI.build_identity(p)["status"] == "index_absent"
    assert PI.read_identity(p) is None
    assert PI.check_identity(p, "x.pdf")["status"] == "absent"
    (p / "panels").mkdir()
    (p / "panels/panel_index.json").write_text(json.dumps({"panels": [
        {"uid": "gone.pdf:xref3", "doc": "gone.pdf", "acquisition": "embedded_stream",
         "content_sha256": "abc", "placements": [{"page": 1, "bbox": [1, 1, 2, 2]}]},
        {"uid": "pmc_figures:pmc:F1.png", "doc": "pmc_figures", "acquisition": "pmc_render",
         "placements": [{"page": None, "bbox": None}]}]}))
    data = PI.build_identity(p)
    assert data["status"] == "built"
    assert data["documents"]["gone.pdf"]["status"] == "absent"
    assert data["panels"]["gone.pdf:xref3"]["status"] == "pdf_absent"
    assert data["counts"] == {**data["counts"], "panels_pdf_absent": 1, "panels_not_pdf_streams": 1,
                              "panels_with_pdf_geometry": 0}
    path = PI.write_identity(p)
    assert path.is_file() and PI.read_identity(p)["status"] == "built"
    (p / "panels/panel_index.json").write_text("{not json")
    assert PI.build_identity(p)["status"] == "index_unreadable"


def test_placements_match_by_occurrence_then_by_box():
    sidecar = {"panels": {"d.pdf:xref1": {"placements": [
        {"page": 1, "occurrence_id": "o1", "parent_bbox": [10, 10, 50, 50], "bbox": [10, 10, 50, 50]},
        {"page": 1, "occurrence_id": "o2", "parent_bbox": [100, 10, 140, 50], "bbox": [100, 10, 140, 50]},
        {"page": 2, "occurrence_id": "o3", "parent_bbox": [10, 10, 50, 50], "bbox": [10, 10, 50, 50]}]}}}
    hit = PI.placements_for(sidecar, "d.pdf:xref1", {"page": 1, "occurrence_id": "o2"})
    assert [h["occurrence_id"] for h in hit] == ["o2"]
    hit = PI.placements_for(sidecar, "d.pdf:xref1", {"page": 1, "bbox": [10.4, 10, 50, 50]})
    assert [h["occurrence_id"] for h in hit] == ["o1"]
    assert [h["occurrence_id"] for h in PI.placements_for(sidecar, "d.pdf:xref1", {"page": 1})] == ["o1", "o2"]
    assert PI.placements_for(sidecar, "d.pdf:xref1", {"page": 3}) == []
    assert PI.placements_for(sidecar, "d.pdf:xref9", {"page": 1}) is None


def test_backfill_counts_every_state_by_name(paper, tmp_path):
    p, _ = paper
    corpus = p.parent
    other = corpus / "10.1--nopdf"
    (other / "panels").mkdir(parents=True)
    (other / "panels/panel_index.json").write_text(json.dumps({"panels": [
        {"uid": "gone.pdf:xref3", "doc": "gone.pdf", "acquisition": "embedded_stream",
         "content_sha256": "abc", "placements": [{"page": 1, "bbox": [1, 1, 2, 2]}]}]}))
    (corpus / "10.1--noindex").mkdir()
    lines = []
    out = PI.backfill(corpus, progress=lines.append)
    assert out["papers"] == 2 and out["written"] == 2 and out["errors"] == 0
    assert out["statuses"] == {"built": 2}
    assert out["totals"]["panels_pdf_absent"] == 1
    assert out["totals"]["panels_with_pdf_geometry"] == 3
    assert (p / "panels/panel_identity.json").is_file()
    assert (other / "panels/panel_identity.json").is_file()
    assert not (corpus / "10.1--noindex/panels").exists()
    assert len(lines) == 2 and "1 without a PDF" in lines[1]
    # Restricted to one paper, and idempotent.
    again = PI.backfill(corpus, papers={p.name})
    assert again["papers"] == 1 and again["built"] == 1
