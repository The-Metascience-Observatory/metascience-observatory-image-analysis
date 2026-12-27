"""The panel-harvest substrate: original bitstreams, placements, exclusions.

Everything the image-duplication detector will trust comes from
`extraction/panels.py`, so this suite pins the facts that module promises:
byte identity survives the round trip through a PDF, placements carry the
geometry the PDF itself asserts, every exclusion is recorded rather than
silent, and "no engine on this machine" / "unreadable file" / "no rasters in
this paper" arrive in three different shapes.

Fixture behaviors pinned by measurement this session on PyMuPDF 1.27.2:
`insert_image` dedupes identical bytes into ONE xref (document-level digest
map), `insert_image(rotate=90)` lands in the placement matrix as a
270-degree rotation in fitz's y-down page space, and a JPEG re-encode via
`Pixmap.tobytes("jpg")` moves the 64-bit pHash by 0 bits on both blocky and
pure-noise textures.
"""
import builtins
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pytest

fitz = pytest.importorskip("fitz")

from metascience_observatory_image_analysis.image_forensics import panels as P  # noqa: E402

from _smoke_paper import SMOKE_PDF, SMOKE_PRESENT, SMOKE_SKIP_REASON  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _texture(seed: int, h: int = 128, w: int = 128, block: int = 8) -> np.ndarray:
    """Deterministic blocky noise: enough low-frequency structure for a stable
    pHash, high enough entropy (~7.5 bits) to clear the texture gate."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(h // block, w // block), dtype=np.uint8)
    return np.kron(small, np.ones((block, block), dtype=np.uint8))


def _png(arr: np.ndarray) -> bytes:
    h, w = arr.shape
    return fitz.Pixmap(fitz.csGRAY, w, h, arr.tobytes(), 0).tobytes("png")


def _make_pdf(path: Path, pages: list) -> Path:
    """pages: one list per page of (rect, png_bytes, insert_image kwargs)."""
    doc = fitz.open()
    for inserts in pages:
        page = doc.new_page(width=612, height=792)
        for rect, stream, kw in inserts:
            page.insert_image(fitz.Rect(*rect), stream=stream, **kw)
    doc.save(path)
    doc.close()
    return path


def _placements_by_bbox(result: dict) -> dict:
    return {tuple(pl["bbox"]): pl
            for pan in result["panels"] for pl in pan["placements"]}


def _hide_fitz(monkeypatch) -> None:
    """Make `import fitz` fail everywhere, leaving every other import alone.

    panels.py imports fitz with a bare `import` statement inside each
    function, so builtins.__import__ is the seam (the preflight suite's
    _break_module patches importlib.import_module, which that module uses;
    this one does not).
    """
    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "fitz":
            raise ImportError(f"No module named {name!r}")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)


# ---------------------------------------------------------------------------
# Round trip: streams in, panels out
# ---------------------------------------------------------------------------


class TestHarvestRoundTrip:
    def test_two_textures_return_as_two_distinct_panels(self, tmp_path):
        a, b = _texture(1), _texture(2)
        pdf = _make_pdf(tmp_path / "two.pdf",
                        [[((72, 72, 272, 272), _png(a), {}),
                          ((300, 400, 500, 600), _png(b), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["success"] is True
        assert res["n_panels"] == 2
        assert res["n_eligible"] == 2
        p1, p2 = res["panels"]
        assert p1["content_sha256"] and p2["content_sha256"]
        assert p1["content_sha256"] != p2["content_sha256"]
        assert p1["phash"] != p2["phash"]
        assert {p1["acquisition"], p2["acquisition"]} == {P.EMBEDDED_STREAM}

    def test_placements_record_page_and_bbox(self, tmp_path):
        a, b = _texture(1), _texture(2)
        pdf = _make_pdf(tmp_path / "two.pdf",
                        [[((72, 72, 272, 272), _png(a), {}),
                          ((300, 400, 500, 600), _png(b), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        by_bbox = _placements_by_bbox(res)
        # Square images in square rects: keep_proportion cannot shrink them,
        # so the recorded bbox IS the insertion rect.
        assert set(by_bbox) == {(72.0, 72.0, 272.0, 272.0),
                                (300.0, 400.0, 500.0, 600.0)}
        assert all(pl["page"] == 1 for pl in by_bbox.values())

    def test_decoded_pixels_hash_like_the_source_array(self, tmp_path):
        """The PNG written per stream is a faithful decode: its pHash equals
        the source array's pHash exactly (0-bit distance, measured), so the
        perceptual tier compares what the authors shipped."""
        a = _texture(1)
        pdf = _make_pdf(tmp_path / "one.pdf",
                        [[((72, 72, 328, 328), _png(a), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        pan = res["panels"][0]
        assert P.hamming64(pan["phash"], P.phash64(a)) == 0
        assert pan["width"] == 128 and pan["height"] == 128
        assert pan["entropy_bits"] > 6.5
        assert Path(pan["image_path"]).is_file()


# ---------------------------------------------------------------------------
# One stream placed twice: duplication the PDF itself asserts
# ---------------------------------------------------------------------------


class TestStreamPlacedTwice:
    def test_the_duplication_is_visible_either_way(self, tmp_path):
        png = _png(_texture(3))
        pdf = _make_pdf(tmp_path / "twice.pdf",
                        [[((72, 72, 272, 272), png, {}),
                          ((300, 400, 500, 600), png, {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        # The contract: same bytes placed twice must surface as duplication,
        # whether fitz stores one xref or two.
        if res["n_panels"] == 1:
            assert len(res["panels"][0]["placements"]) == 2
        else:
            assert res["n_panels"] == 2
            shas = [pan["content_sha256"] for pan in res["panels"]]
            assert shas[0] == shas[1] != ""

    def test_pin_what_fitz_actually_does(self, tmp_path):
        """PyMuPDF 1.27.2 dedupes identical inserted bytes into ONE xref
        (measured this session), so the duplication arrives as one panel with
        two placements. If a fitz upgrade stops deduping, this pin fails and
        the detector's same_xref tier needs re-verifying -- that is the point.
        """
        png = _png(_texture(3))
        pdf = _make_pdf(tmp_path / "twice.pdf",
                        [[((72, 72, 272, 272), png, {}),
                          ((300, 400, 500, 600), png, {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["xref"] is not None
        boxes = {tuple(pl["bbox"]) for pl in pan["placements"]}
        assert boxes == {(72.0, 72.0, 272.0, 272.0),
                         (300.0, 400.0, 500.0, 600.0)}


# ---------------------------------------------------------------------------
# Placement geometry
# ---------------------------------------------------------------------------


class TestRotatedPlacement:
    def test_rotation_is_read_off_the_placement_matrix(self, tmp_path):
        a, b = _texture(4), _texture(5)
        pdf = _make_pdf(tmp_path / "rot.pdf",
                        [[((72, 72, 272, 272), _png(a), {}),
                          ((300, 400, 500, 600), _png(b), {"rotate": 90})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        by_bbox = _placements_by_bbox(res)
        upright = by_bbox[(72.0, 72.0, 272.0, 272.0)]
        rotated = by_bbox[(300.0, 400.0, 500.0, 600.0)]
        assert upright["rotation_deg"] == 0.0
        assert upright["mirrored"] is False
        # insert_image(rotate=90) lands in fitz's y-down page space as a
        # 270-degree placement matrix (atan2 convention; measured this
        # session on PyMuPDF 1.27.2). The load-bearing fact is that a rotated
        # placement is distinguishable from an upright one.
        assert rotated["rotation_deg"] == 270.0
        assert rotated["mirrored"] is False
        assert rotated["rotation_deg"] != upright["rotation_deg"]


# ---------------------------------------------------------------------------
# Exclusions: recorded, never silent
# ---------------------------------------------------------------------------


class TestExclusions:
    def test_a_32px_icon_is_recorded_but_withheld(self, tmp_path):
        icon = _texture(6, h=32, w=32, block=4)
        pdf = _make_pdf(tmp_path / "tiny.pdf",
                        [[((72, 72, 104, 104), _png(icon), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 1          # present, not dropped
        assert res["n_eligible"] == 0
        assert res["n_skipped"]["tiny"] == 1
        pan = res["panels"][0]
        assert pan["skip_reason"] == "tiny"
        assert (pan["width"], pan["height"]) == (32, 32)

    def test_a_logo_on_four_pages_is_page_furniture(self, tmp_path):
        logo = _png(_texture(7))
        rect = (500, 20, 580, 100)
        pdf = _make_pdf(tmp_path / "furniture.pdf",
                        [[(rect, logo, {})] for _ in range(4)])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 1          # one stream, reused across pages
        assert res["n_eligible"] == 0
        assert res["n_skipped"]["page_furniture"] == 1
        pan = res["panels"][0]
        assert pan["skip_reason"] == "page_furniture"
        assert sorted({pl["page"] for pl in pan["placements"]}) == [1, 2, 3, 4]
        assert any("furniture" in w for w in pan["warnings"])

    def test_the_verdict_lands_on_the_group_not_on_the_last_panel(self, tmp_path):
        """THE PROPERTY EVERY OTHER FIXTURE IN THIS FILE LACKS: the furniture
        panel is not the last one harvested.

        `_classify_furniture` iterates content GROUPS, but its body used the
        leftover `panel` variable from the grouping loop, which holds
        `panels[-1]`. So the verdict reached about the logo was applied to
        whichever stream happened to be harvested last. It fails BOTH ways at
        once -- the masthead stays eligible and a data panel is withheld -- and
        it shipped green on 2026-08-17 because in every existing fixture the
        furniture panel IS the last one, and `n_skipped` is recomputed by
        rescanning, so the counter agreed with itself.

        Here the logo is on every page and the data panel appears only on the
        last page, so the logo sorts first and the data panel is `panels[-1]`.
        """
        logo = _png(_texture(31))
        data = _png(_texture(32))
        corner = (500, 20, 580, 100)
        figure = (100, 300, 400, 600)
        pages = [[(corner, logo, {})] for _ in range(4)]
        pages[-1].append((figure, data, {}))
        res = P.extract_panels(_make_pdf(tmp_path / "both.pdf", pages),
                               out_dir=tmp_path / "panels")
        withheld = [p for p in res["panels"] if p["skip_reason"] == "page_furniture"]
        eligible = [p for p in res["panels"] if not p["skip_reason"]]

        assert len(withheld) == 1, (
            f"exactly one stream is furniture; got {[p['panel_id'] for p in withheld]}")
        assert len(eligible) == 1, "the data panel must survive"
        # The furniture one is the stream placed on all four pages.
        assert len({pl["page"] for pl in withheld[0]["placements"]}) == 4
        # ...and the survivor is the one placed once, on the last page.
        assert len(eligible[0]["placements"]) == 1
        assert res["n_eligible"] == 1

    def test_one_odd_placement_does_not_rescue_a_masthead(self, tmp_path):
        """The bug that let a journal masthead through as a data panel.

        MEASURED on `10.18103--mra.v11i8.4345`: the masthead sits at one
        identical spot on 13 pages, PLUS one larger cover copy on page 1.
        The screen used to require every per-page anchor to agree within
        6 pt, so the cover copy (36.6 pt lower) defeated it and all 13
        header placements were reported as panel reuse across figures.
        Slot voting ignores the outlier.
        """
        logo = _png(_texture(21))
        header = (71.5, 6.6, 112.5, 47.5)
        cover = (72, 43, 198, 169)              # the page-1 outlier
        pages = [[(cover, logo, {})]] + [[(header, logo, {})] for _ in range(5)]
        res = P.extract_panels(_make_pdf(tmp_path / "masthead.pdf", pages),
                               out_dir=tmp_path / "panels")
        pan = res["panels"][0]
        assert pan["skip_reason"] == "page_furniture"
        assert res["n_eligible"] == 0
        assert any("5 pages" in w for w in pan["warnings"]), pan["warnings"]

    def test_a_logo_alternating_between_facing_corners_is_furniture(self, tmp_path):
        """MEASURED on `10.4137--jen.s25521`: the publisher logo alternates
        between outer corners on facing pages (x~539 / x~36), so the two
        anchors sit ~500 pt apart and no single tolerance box holds them.
        Each corner is its own slot and clears the page threshold alone."""
        logo = _png(_texture(22))
        left, right = (35.8, 30.9, 57.1, 54.2), (538.8, 30.9, 560.1, 54.2)
        pages = [[(right if i % 2 else left, logo, {})] for i in range(6)]
        res = P.extract_panels(_make_pdf(tmp_path / "mirrored.pdf", pages),
                               out_dir=tmp_path / "panels")
        assert res["panels"][0]["skip_reason"] == "page_furniture"
        assert res["n_eligible"] == 0

    def test_a_full_page_advert_on_two_pages_is_furniture(self, tmp_path):
        """MEASURED on five `10.2174--*` (Bentham) papers, which share one
        image (sha `e1a7a7da...`) laid down at 595x842 pt -- the whole A4
        sheet -- on two pages each. Two pages is under the 3-page rule and
        it is far too large for the margin rule, so page COVERAGE is what
        identifies it."""
        advert = _png(_texture(23, h=300, w=210))
        full = (0, 0, 595.2, 841.9)
        res = P.extract_panels(
            _make_pdf(tmp_path / "advert.pdf", [[(full, advert, {})]] * 2),
            out_dir=tmp_path / "panels")
        pan = res["panels"][0]
        assert pan["skip_reason"] == "page_furniture"
        assert any("whole page" in w for w in pan["warnings"]), pan["warnings"]

    SHEET = (0, 0, 612, 792)

    def _scan(self, tmp_path, n_pages, seed=60, extra=None):
        pages = [[(self.SHEET, _png(_texture(seed + i, h=264, w=204, block=4)),
                   {"keep_proportion": False})] for i in range(n_pages)]
        for page, insert in (extra or []):
            pages[page].append(insert)
        return P.extract_panels(_make_pdf(tmp_path / "scan.pdf", pages),
                                out_dir=tmp_path / "panels")

    def test_a_scanned_document_is_scanned_pages_not_furniture(self, tmp_path):
        """One DIFFERENT picture covering the whole sheet on every page is a
        scan, not a publisher advert. MEASURED 2026-10-01: 10 of
        masliah_subset's 26 `all_panels_withheld` papers were Acrobat 3.0
        Capture / PageGenie scans withheld as "a background, advert or
        cover plate", because the full-page rule's page count had fallen to
        one with the margin rule's (48eb1fa6)."""
        res = self._scan(tmp_path, 4)
        assert res["n_panels"] == 4 and res["n_eligible"] == 0
        assert res["n_skipped"]["scanned_page"] == 4
        assert res["n_skipped"]["page_furniture"] == 0
        assert {p["skip_reason"] for p in res["panels"]} == {"scanned_page"}
        assert all(any("scanned document" in w for w in p["warnings"])
                   for p in res["panels"])

    def test_a_page_image_overhanging_its_sheet_is_displayed(self, tmp_path):
        """Every masliah scan page image is placed 0.24 pt off its sheet, so
        its placement is `partial`. A partial placement IS shown: it must
        not be called never_displayed, nor counted a second time."""
        pages = [[((0, -0.24, 612, 791.76),
                   _png(_texture(65 + i, h=264, w=204, block=4)),
                   {"keep_proportion": False})] for i in range(2)]
        res = P.extract_panels(_make_pdf(tmp_path / "overhang.pdf", pages),
                               out_dir=tmp_path / "panels")
        assert {pl["visibility"] for p in res["panels"]
                for pl in p["placements"]} == {"partial"}
        assert {p["skip_reason"] for p in res["panels"]} == {"scanned_page"}
        assert not any(p["never_displayed"] for p in res["panels"])
        assert res["n_skipped"]["never_displayed"] == 0
        assert not any("no reader sees it" in w for p in res["panels"]
                       for w in p["warnings"])

    def test_a_one_page_scan_is_a_scan(self, tmp_path):
        """The scanned one-page abstracts (Acrobat Image Conversion)."""
        res = self._scan(tmp_path, 1)
        assert res["panels"][0]["skip_reason"] == "scanned_page"

    def test_a_lone_full_sheet_picture_is_neither_furniture_nor_a_scan(
            self, tmp_path):
        """One full-sheet picture in a four-page born-digital document: not
        repeated (so not an advert) and one page in four (so not a scan)."""
        pages = [[(self.SHEET, _png(_texture(70, h=264, w=204, block=4)),
                   {"keep_proportion": False})], [], [], []]
        res = P.extract_panels(_make_pdf(tmp_path / "plate.pdf", pages),
                               out_dir=tmp_path / "panels")
        assert res["panels"][0]["skip_reason"] is None
        assert res["n_eligible"] == 1

    def test_a_figure_laid_over_a_scanned_page_stays_eligible(self, tmp_path):
        """Mixed-raster scans (10.1002/ana.410290409) lay a separate figure
        picture over the page image; only the page images are withheld."""
        fig = ((100, 300, 400, 500), _png(_texture(80)), {})
        res = self._scan(tmp_path, 3, extra=[(1, fig)])
        by_reason = sorted(str(p["skip_reason"]) for p in res["panels"])
        assert by_reason == ["None", "scanned_page", "scanned_page", "scanned_page"]
        assert res["n_eligible"] == 1

    # The Elsevier tree logo as measured on sajani_s_lakka_rw20260922: once per
    # paper, page 1, 60x65 pt, bottom edge at 17% of the page -- below the 10%
    # margin band, so it matched across four Elsevier papers.
    TREE = (33, 73, 92, 138)

    def _one(self, tmp_path, pages, **kw):
        res = P.extract_panels(_make_pdf(tmp_path / "hdr.pdf", pages),
                               out_dir=tmp_path / "panels", **kw)
        return res, res["panels"][0]

    def test_a_first_page_header_logo_placed_once_is_furniture(self, tmp_path):
        res, pan = self._one(tmp_path, [[(self.TREE, _png(_texture(41)), {})], []])
        assert pan["skip_reason"] == "page_furniture"
        assert any("first-page header" in w for w in pan["warnings"]), pan["warnings"]
        assert res["n_eligible"] == 0

    def test_a_captioned_image_in_the_header_block_is_kept(self, tmp_path):
        figs = [{"page": 1, "bbox": [20, 60, 110, 150], "label": "Figure 1"}]
        _, pan = self._one(tmp_path, [[(self.TREE, _png(_texture(42)), {})]],
                           figures_result=figs)
        assert pan["placements"][0]["figure_label"] == "Figure 1"
        assert pan["skip_reason"] is None

    def test_the_same_logo_on_page_two_is_kept(self, tmp_path):
        _, pan = self._one(tmp_path, [[], [(self.TREE, _png(_texture(43)), {})]])
        assert pan["skip_reason"] is None

    def test_a_header_image_larger_than_a_mark_is_kept(self, tmp_path):
        _, pan = self._one(tmp_path, [[((33, 60, 133, 160), _png(_texture(44)), {})]])
        assert pan["skip_reason"] is None

    def test_a_small_page_one_image_below_the_header_block_is_kept(self, tmp_path):
        _, pan = self._one(tmp_path, [[((33, 300, 92, 365), _png(_texture(45)), {})]])
        assert pan["skip_reason"] is None

    def test_two_real_panels_side_by_side_are_not_furniture(self, tmp_path):
        """The control the three rules above must not break: ordinary data
        panels on one page stay eligible."""
        pdf = _make_pdf(tmp_path / "real.pdf",
                        [[((72, 300, 300, 500), _png(_texture(24)), {}),
                          ((320, 300, 548, 500), _png(_texture(25)), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_eligible"] == 2
        assert res["n_skipped"]["page_furniture"] == 0

    def test_strips_of_one_photo_are_tile_members(self, tmp_path):
        photo = _texture(8, h=200, w=400)
        top, bottom = photo[:100], photo[100:]
        # Flush strips: bottom edge of the first rect IS the top edge of the
        # second (gap 0 < 1.5pt), and together they fill their bounding box.
        pdf = _make_pdf(
            tmp_path / "tiles.pdf",
            [[((100, 100, 500, 200), _png(top), {"keep_proportion": False}),
              ((100, 200, 500, 300), _png(bottom), {"keep_proportion": False})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 2
        assert res["n_skipped"]["tile_member"] == 2
        assert all(pan["skip_reason"] == "tile_member" for pan in res["panels"])
        assert all(any("sliced" in w for w in pan["warnings"])
                   for pan in res["panels"])

    def test_the_panel_budget_announces_its_truncation(self, tmp_path):
        """A harvest that stopped early must say every count below it
        UNDER-counts; a truncated sweep reading as a complete one is the
        failure this repo names in its invariants."""
        a, b = _texture(24), _texture(25)
        pdf = _make_pdf(tmp_path / "two.pdf",
                        [[((72, 72, 272, 272), _png(a), {}),
                          ((300, 400, 500, 600), _png(b), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", max_panels=1)
        assert res["success"] is True
        assert res["truncated"] is True
        assert res["n_panels"] == 1
        assert any("UNDER-count" in w and "PARTIAL" in w
                   for w in res["warnings"])

    def test_tiny_icons_do_not_spend_the_panel_budget(self, tmp_path):
        """MEASURED 2026-10-01 on 10.1038/ncb2090: the 200-stream budget was
        spent by page 8, 71 of it on `tiny` icons, and the figures PubPeer
        questions on pages 16-22 were never harvested. Icons on every page
        and the real panels last: the budget must still reach them."""
        icons = [((20 + 30 * k, 20, 44 + 30 * k, 44),
                  _png(_texture(200 + 10 * i + k, h=24, w=24, block=4)), {})
                 for i in range(3) for k in range(2)]
        pages = [icons[2 * i:2 * i + 2] for i in range(3)]
        pages.append([((72, 300, 272, 500), _png(_texture(91)), {}),
                      ((300, 300, 500, 500), _png(_texture(92)), {})])
        res = P.extract_panels(_make_pdf(tmp_path / "icons.pdf", pages),
                               out_dir=tmp_path / "panels", max_panels=2)
        assert res["truncated"] is False
        assert res["n_skipped"]["tiny"] == 6
        assert res["n_eligible"] == 2

    def test_the_hard_cap_still_bounds_a_pdf_of_icons(self, tmp_path):
        """Tiny streams are still decoded, so their number is capped at
        `_STREAM_HARD_CAP_FACTOR` x the budget, and the stop is named."""
        icons = [((20 + 30 * k, 20, 44 + 30 * k, 44),
                  _png(_texture(300 + k, h=24, w=24, block=4)), {})
                 for k in range(P._STREAM_HARD_CAP_FACTOR + 1)]
        pages = [icons, [((72, 300, 272, 500), _png(_texture(93)), {})]]
        res = P.extract_panels(_make_pdf(tmp_path / "cap.pdf", pages),
                               out_dir=tmp_path / "panels", max_panels=1)
        assert res["truncated"] is True
        assert res["n_panels"] == P._STREAM_HARD_CAP_FACTOR
        assert any(w.startswith("stream hard cap") and "page 1" in w
                   and "PARTIAL" in w for w in res["warnings"]), res["warnings"]

    def test_an_unlocatable_placement_is_named_not_silently_dropped(
            self, tmp_path, monkeypatch):
        """The renderer inventory failing costs the panel every placement -- so
        tier-1 reuse counting and figure mapping stop covering it, and the
        panel has to say so rather than looking like a stream nobody placed.
        """
        pdf = _make_pdf(tmp_path / "one.pdf",
                        [[((72, 72, 272, 272), _png(_texture(26)), {})]])

        def _boom(self, hashes=False, **kwargs):
            raise RuntimeError("mupdf: cannot compute image inventory")

        monkeypatch.setattr(fitz.Page, "get_image_info", _boom)
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["success"] is True
        pan = res["panels"][0]
        assert pan["placements"] == []
        assert any("image inventory" in w and "unresolved" in w
                   for w in pan["warnings"])

    def test_a_guttered_grid_is_not_a_sliced_photo(self, tmp_path):
        """The control that keeps tile_member honest: two DIFFERENT panels
        separated by a 12pt gutter are a figure layout, not strips."""
        tex_a = _texture(9, h=100, w=400, block=4)
        tex_b = _texture(10, h=100, w=400, block=4)
        pdf = _make_pdf(
            tmp_path / "gutter.pdf",
            [[((100, 100, 500, 200), _png(tex_a), {"keep_proportion": False}),
              ((100, 212, 500, 312), _png(tex_b), {"keep_proportion": False})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 2
        assert res["n_eligible"] == 2
        assert res["n_skipped"]["tile_member"] == 0
        assert all(pan["skip_reason"] is None for pan in res["panels"])


# ---------------------------------------------------------------------------
# Refusal shapes: unreadable / no engine / genuinely no rasters
# ---------------------------------------------------------------------------


class TestRefusalShapes:
    def _corrupt_startxref(self, tmp_path) -> Path:
        """A PDF whose xref offset is destroyed: MuPDF opens it only by
        rebuilding, which sets is_repaired -- the readable-but-reconstructed
        case the in-module guard covers."""
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "hello")
        good = tmp_path / "good.pdf"
        doc.save(good)
        doc.close()
        data = bytearray(good.read_bytes())
        j = data.rfind(b"startxref") + len(b"startxref\n")
        k = data.find(b"\n", j)
        data[j:k] = b"9" * (k - j)
        bad = tmp_path / "badxref.pdf"
        bad.write_bytes(bytes(data))
        return bad

    def test_a_repaired_pdf_refuses_and_says_unknown_not_absent(self, tmp_path):
        res = P.extract_panels(self._corrupt_startxref(tmp_path),
                               out_dir=tmp_path / "out")
        assert res["success"] is False
        assert res["unreadable"] is True
        assert "UNKNOWN, not absent" in res["error"]
        assert res["n_panels"] == 0
        assert any("do not report n_panels: 0 as a property of this paper" in w
                   for w in res["warnings"])

    def test_garbage_bytes_refuse_structurally(self, tmp_path):
        # Regression: fitz.open RAISED on non-PDF bytes before the
        # page_count/is_repaired guard could run; the refusal is now returned
        # structurally like every other unreadable input.
        junk = tmp_path / "junk.pdf"
        junk.write_bytes(b"this is definitely not a pdf " * 64)
        res = P.extract_panels(junk, out_dir=tmp_path / "out")
        assert res["success"] is False
        assert res["unreadable"] is True
        assert "UNKNOWN, not absent" in res["error"]

    def test_missing_engine_names_the_installation_not_the_paper(
            self, tmp_path, monkeypatch):
        target = tmp_path / "paper.pdf"
        target.write_bytes(b"%PDF-1.4 never opened: the import fails first")
        _hide_fitz(monkeypatch)
        res = P.extract_panels(target, out_dir=tmp_path / "out")
        assert res["success"] is False
        assert res["panels_unavailable"] is True
        assert "unreadable" not in res         # a THIRD shape, not this one
        assert "installation" in res["error"]
        assert "NOT of the paper" in res["error"]
        assert "PyMuPDF is not installed" in res["error"]
        assert res["engine_status"]["available"] is False

    def test_byte_identity_survives_a_missing_decoder(self, tmp_path,
                                                      monkeypatch):
        """Supplement harvest without fitz: sha256 still lands (hashing needs
        no decoder), pixels honestly refuse with a named caveat."""
        png = _png(_texture(5))                # built BEFORE fitz is hidden
        paper = tmp_path / "paper"
        paper.mkdir()
        (paper / "figS2.png").write_bytes(png)
        _hide_fitz(monkeypatch)
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True
        pan = res["panels"][0]
        assert pan["content_sha256"] == hashlib.sha256(png).hexdigest()
        assert pan["phash"] is None
        assert "PyMuPDF absent" in pan["decode_caveat"]

    def test_engine_status_in_this_environment(self):
        # fitz is importorskip'd above, so on any machine that runs this test
        # the harvest engine must probe available.
        st = P.panel_engine_status()
        assert st["available"] is True
        assert isinstance(st["transformed_tier_available"], bool)
        assert {e["engine"] for e in st["engines"]} == {"fitz", "cv2", "panel_detector"}
        # The learned detector is optional data on this machine, never
        # assumed either way; the row must SAY which.
        row = next(e for e in st["engines"] if e["engine"] == "panel_detector")
        assert isinstance(row["available"], bool)
        assert row["available"] == st["learned_panel_detector_available"]
        assert row["install"] and row["cost_of_absence"]

    def test_zero_rasters_is_a_result_with_the_coverage_sentence(self, tmp_path):
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Results: the mean was 3.53 (n=30).")
        pdf = tmp_path / "textonly.pdf"
        doc.save(pdf)
        doc.close()
        res = P.extract_panels(pdf, out_dir=tmp_path / "out")
        assert res["success"] is True
        assert res["n_panels"] == 0
        assert any("nothing was compared, and nothing is cleared" in w
                   for w in res["warnings"])
        # The zero-harvest shape must never carry the refusal markers.
        assert "panels_unavailable" not in res
        assert "unreadable" not in res


# ---------------------------------------------------------------------------
# MuPDF format complaints: noise, not a harvest failure
# ---------------------------------------------------------------------------


class _FakeMupdfTools:
    """Enough of fitz.TOOLS to pin mute + drain without a malformed PDF."""

    def __init__(self, messages: str = ""):
        self.errors_on = True
        self.warnings_on = True
        self.messages = messages

    def mupdf_display_errors(self, on=None):
        if on is None:
            return self.errors_on
        self.errors_on = bool(on)
        return self.errors_on

    def mupdf_display_warnings(self, on=None):
        if on is None:
            return self.warnings_on
        self.warnings_on = bool(on)
        return self.warnings_on

    def mupdf_warnings(self, reset=1):
        text = self.messages
        if reset:
            self.messages = ""
        return text

    def reset_mupdf_warnings(self):
        self.messages = ""


class TestMupdfFormatNotes:
    def test_mute_turns_stderr_display_off(self, monkeypatch):
        tools = _FakeMupdfTools()
        monkeypatch.setattr(fitz, "TOOLS", tools)
        P._mute_mupdf()
        assert tools.errors_on is False
        assert tools.warnings_on is False

    def test_drain_prefixes_and_dedupes(self, monkeypatch):
        tools = _FakeMupdfTools(
            "format error: No common ancestor in structure tree\n"
            "format error: No common ancestor in structure tree\n"
            "syntax error: ICC profile (N=3) is not Gray\n")
        monkeypatch.setattr(fitz, "TOOLS", tools)
        notes = P._drain_mupdf_warnings()
        assert notes == [
            "MuPDF format note: format error: No common ancestor in structure tree",
            "MuPDF format note: syntax error: ICC profile (N=3) is not Gray",
        ]
        assert tools.messages == ""

    def test_format_notes_do_not_make_a_readable_pdf_unreadable(
            self, tmp_path, monkeypatch):
        """ICC / structure-tree complaints are warnings on a successful
        harvest. Treating them as unreadable would drop perceptual tiers
        (the pdfplumber fallback) on papers that already decoded."""
        monkeypatch.setattr(
            P, "_drain_mupdf_warnings",
            lambda: ["MuPDF format note: format error: cmsOpenProfileFromMem failed"])
        pdf = _make_pdf(tmp_path / "ok.pdf",
                        [[((72, 72, 272, 272), _png(_texture(21)), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "out")
        assert res["success"] is True
        assert "unreadable" not in res
        assert res["n_panels"] == 1
        assert any("cmsOpenProfileFromMem" in w for w in res["warnings"])
        assert not any("pdfplumber" in w for w in res["warnings"])


# ---------------------------------------------------------------------------
# pHash / hamming / texture measures
# ---------------------------------------------------------------------------


class TestPerceptualHash:
    def test_identical_arrays_hash_identically(self):
        a = _texture(11)
        assert P.phash64(a) == P.phash64(a.copy())
        assert P.hamming64(P.phash64(a), P.phash64(a)) == 0

    def test_hamming_counts_every_bit(self):
        assert P.hamming64("0" * 16, "f" * 16) == 64
        assert P.hamming64("0" * 16, "0" * 15 + "1") == 1

    def test_jpeg_reencode_is_a_near_duplicate(self):
        """A lossy re-encode of the same pixels must stay within the
        near-duplicate band (<= 4 bits; measured 0 this session at PyMuPDF's
        default JPEG quality)."""
        arr = _texture(12, h=256, w=256, block=16)
        pix = fitz.Pixmap(fitz.csGRAY, 256, 256, arr.tobytes(), 0)
        back = fitz.Pixmap(pix.tobytes("jpg"))
        arr2 = np.frombuffer(back.samples, dtype=np.uint8).reshape(
            back.height, back.width, back.n)[:, :, 0]
        assert P.hamming64(P.phash64(arr), P.phash64(arr2)) <= 4

    def test_independent_textures_are_far_apart(self):
        # Independent 64-bit hashes expect ~32 differing bits; >16 is the
        # separation the near-duplicate threshold above relies on.
        d = P.hamming64(P.phash64(_texture(13)), P.phash64(_texture(14)))
        assert d > 16


class TestTextureMeasures:
    def test_a_blank_panel_is_zero_bits(self):
        flat = np.full((64, 64), 128, dtype=np.uint8)
        assert P.shannon_entropy_bits(flat) == 0.0
        assert P.top_bin_fraction(flat) == 1.0

    def test_noise_is_high_entropy(self):
        noise = np.random.default_rng(15).integers(
            0, 256, size=(256, 256), dtype=np.uint8)
        assert P.shannon_entropy_bits(noise) > 7.0
        assert P.top_bin_fraction(noise) < 0.05


# ---------------------------------------------------------------------------
# Supplement-container harvest
# ---------------------------------------------------------------------------


class TestSupplementHarvest:
    def test_docx_media_arrives_with_original_bytes_hashed(self, tmp_path):
        media = _png(_texture(16))
        paper = tmp_path / "paper"
        paper.mkdir()
        with zipfile.ZipFile(paper / "supp2.docx", "w") as zf:
            zf.writestr("word/document.xml", "<w:document/>")
            zf.writestr("word/media/image1.png", media)
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True
        assert res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["acquisition"] == P.SUPPLEMENT_MEDIA
        assert pan["panel_id"] == "media:supp2.docx/image1.png"
        # sha256 is over the member's ORIGINAL bytes, not a re-encode.
        assert pan["content_sha256"] == hashlib.sha256(media).hexdigest()
        assert pan["skip_reason"] is None
        assert pan["phash"]                   # decoded, so perceptual tiers see it

    def test_an_lfs_pointer_stub_is_missing_not_empty(self, tmp_path):
        paper = tmp_path / "paper"
        paper.mkdir()
        (paper / "figS1.png").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:deadbeef\nsize 12345\n")
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True
        assert res["n_panels"] == 0
        assert res["n_skipped"]["lfs_stub"] == 1
        assert any("MISSING" in w for w in res["warnings"])

    def test_a_garbage_container_is_unread_not_imageless(self, tmp_path):
        paper = tmp_path / "paper"
        paper.mkdir()
        (paper / "broken.docx").write_bytes(b"certainly not a zip container")
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["success"] is True
        assert res["n_panels"] == 0
        assert res["n_skipped"]["unreadable_container"] == 1
        assert any("UNREAD" in w for w in res["warnings"])

    def test_a_missing_directory_refuses_instead_of_raising(self, tmp_path):
        """Guards return, never raise: `iterdir` on a path that is not a
        directory raised out of the harvest, and the detector pools this
        result alongside PDF harvests where that would end the whole run."""
        res = P.harvest_supplement_media(tmp_path / "no_such_paper",
                                         out_dir=tmp_path / "out")
        assert res["success"] is False
        assert res["unreadable"] is True
        assert "UNKNOWN, not absent" in res["error"]
        assert res["n_panels"] == 0
        assert any("do not report n_panels: 0" in w for w in res["warnings"])

    def test_a_file_where_a_directory_belongs_takes_the_same_shape(self,
                                                                   tmp_path):
        not_a_dir = tmp_path / "paper.pdf"
        not_a_dir.write_bytes(b"%PDF-1.4")
        res = P.harvest_supplement_media(not_a_dir, out_dir=tmp_path / "out")
        assert res["success"] is False and res["unreadable"] is True
        assert "not a directory" in res["error"]

    def test_the_media_budget_announces_its_truncation(self, tmp_path):
        """Silent truncation is the failure mode this whole module is built
        against: two supplement images, a budget of one, and the harvest must
        say the counts UNDER-count rather than reporting one image."""
        paper = tmp_path / "paper"
        paper.mkdir()
        for i in (1, 2):
            (paper / f"figS{i}.png").write_bytes(_png(_texture(20 + i)))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out",
                                         max_files=1)
        assert res["success"] is True
        assert res["n_panels"] == 1
        assert res["truncated"] is True
        assert any("UNDER-count" in w and "PARTIAL" in w
                   for w in res["warnings"])

    def test_media_in_a_supplementary_subdirectory_is_reached(self, tmp_path):
        """The corpus fetcher records its manifest under `supplementary/`.
        If a layout change ever put the FILES there too, a top-level-only
        scan would report zero supplement images -- which reads as a clean
        paper, and supplementary raw blots are the highest-yield channel
        this harvest has."""
        png = _png(_texture(31))
        paper = tmp_path / "paper"
        (paper / "supplementary").mkdir(parents=True)
        (paper / "supplementary" / "blot1.png").write_bytes(png)
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        assert res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["panel_id"] == "media:supplementary/blot1.png"
        assert pan["content_sha256"] == hashlib.sha256(png).hexdigest()

    def test_a_subdirectory_file_does_not_collide_with_a_top_level_one(
            self, tmp_path):
        """Same basename, two directories, two DIFFERENT images. Keying on
        `.name` would give both the same uid, and every downstream map is
        keyed by uid -- so one image would silently replace the other."""
        paper = tmp_path / "paper"
        (paper / "supplementary").mkdir(parents=True)
        (paper / "blot.png").write_bytes(_png(_texture(32)))
        (paper / "supplementary" / "blot.png").write_bytes(_png(_texture(33)))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out")
        ids = {p["panel_id"] for p in res["panels"]}
        assert ids == {"media:blot.png", "media:supplementary/blot.png"}

    def test_the_harvests_own_output_is_never_re_ingested(self, tmp_path):
        """`panels/` is where this harvest WRITES. Walking it would compare
        every panel against the PNG it was rendered from and manufacture a
        byte-identical match on every paper in the corpus."""
        paper = tmp_path / "paper"
        (paper / "panels").mkdir(parents=True)
        (paper / "panels" / "xref7.png").write_bytes(_png(_texture(34)))
        res = P.harvest_supplement_media(paper, out_dir=paper / "panels")
        assert res["n_panels"] == 0

    def test_an_untruncated_media_harvest_says_so(self, tmp_path):
        paper = tmp_path / "paper"
        paper.mkdir()
        (paper / "figS1.png").write_bytes(_png(_texture(23)))
        res = P.harvest_supplement_media(paper, out_dir=tmp_path / "out",
                                         max_files=1)
        # The budget is exactly met, and nothing was dropped: claiming
        # partiality here would be as wrong as hiding it above.
        assert res["truncated"] is False
        assert not any("PARTIAL" in w for w in res["warnings"])


# ---------------------------------------------------------------------------
# Figure mapping
# ---------------------------------------------------------------------------


class TestFigureMapping:
    FIGURES = [{"page": 1, "bbox": [72, 90, 560, 450], "label": "Figure 1"}]

    def test_containment_assigns_the_label_and_outside_is_none(self, tmp_path):
        a, b = _texture(17), _texture(18)
        pdf = _make_pdf(tmp_path / "fig.pdf",
                        [[((100, 100, 300, 300), _png(a), {}),
                          ((100, 500, 300, 700), _png(b), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels",
                               figures_result=self.FIGURES)
        by_bbox = _placements_by_bbox(res)
        assert by_bbox[(100.0, 100.0, 300.0, 300.0)]["figure_label"] == "Figure 1"
        assert by_bbox[(100.0, 500.0, 300.0, 700.0)]["figure_label"] is None

    def test_no_figures_result_means_no_labels(self, tmp_path):
        pdf = _make_pdf(tmp_path / "fig.pdf",
                        [[((100, 100, 300, 300), _png(_texture(17)), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert all(pl["figure_label"] is None
                   for pl in _placements_by_bbox(res).values())

    def test_minority_overlap_is_not_claimed_by_the_figure(self):
        # Regression: the majority-overlap requirement was a no-op
        # (`else best` where `else None` was meant), so a placement 4% inside
        # a figure region inherited its label.
        label, basis = P._map_placement_to_figure(
            1, (0.0, 0.0, 100.0, 100.0),
            [{"page": 1, "bbox": [40.0, 40.0, 60.0, 60.0], "label": "Figure 9"}])
        assert label is None and basis is None

    def test_a_contained_placement_says_how_it_was_labelled(self, tmp_path):
        pdf = _make_pdf(tmp_path / "fig.pdf",
                        [[((100, 100, 300, 300), _png(_texture(17)), {}),
                          ((100, 500, 300, 700), _png(_texture(18)), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels",
                               figures_result=self.FIGURES)
        by_bbox = _placements_by_bbox(res)
        inside = by_bbox[(100.0, 100.0, 300.0, 300.0)]
        outside = by_bbox[(100.0, 500.0, 300.0, 700.0)]
        assert (inside["figure_label"], inside["label_basis"]) == \
            ("Figure 1", "same_page_caption")
        assert (outside["figure_label"], outside["label_basis"]) == (None, None)
        # The page holds a labelled placement, so it is not an unlabelled page.
        assert res["n_pages_unlabelled"] == 0
        assert not any(w.startswith("figure_label_unassigned") for w in res["warnings"])


def _with_text(pdf: Path, page_index: int, pos: tuple, text: str) -> Path:
    """The same PDF with `text` in page `page_index`'s text layer (0-based)."""
    out = pdf.with_name(pdf.stem + "_text.pdf")
    doc = fitz.open(pdf)
    doc[page_index].insert_text(pos, text)
    doc.save(out)
    doc.close()
    return out


class TestAdjacentPageCaptionLabels:
    """Phase 5: a figure whose caption sits on the NEXT page, opening with
    "(see figure on previous page)", used to be a silent None. With the
    opt-in flag it is labelled from that pointer when the page holds ONE
    candidate region; without it the page is named in the warnings and
    counted, never silently unlabelled."""

    BIG = (72, 72, 472, 372)          # 400x300 pt = 25% of a Letter page

    def _pdf(self, tmp_path, page2, pointer="(see figure on previous page) "
                                            "Figure 3. Confocal images of treated neurons."):
        pdf = _make_pdf(tmp_path / "adj.pdf", [[], page2, []])
        return _with_text(pdf, 2, (72, 100), pointer)

    def _run(self, pdf, tmp_path, **kw):
        return P.extract_panels(pdf, out_dir=tmp_path / "panels",
                                figures_result={"figures": []}, **kw)

    def test_flag_on_labels_the_previous_page_from_the_pointer(self, tmp_path):
        pdf = self._pdf(tmp_path, [(self.BIG, _png(_texture(31)), {})])
        res = self._run(pdf, tmp_path, adjacent_caption_labels=True)
        [pl] = list(_placements_by_bbox(res).values())
        assert (pl["figure_label"], pl["label_basis"]) == \
            ("Figure 3", "adjacent_page_pointer")
        assert res["n_pages_unlabelled"] == 0
        assert not any(w.startswith("figure_label_unassigned") for w in res["warnings"])

    def test_flag_off_is_a_named_warning_and_a_count_not_a_silent_none(self, tmp_path):
        pdf = self._pdf(tmp_path, [(self.BIG, _png(_texture(31)), {})])
        res = self._run(pdf, tmp_path)
        [pl] = list(_placements_by_bbox(res).values())
        assert (pl["figure_label"], pl["label_basis"]) == (None, None)
        assert res["n_pages_unlabelled"] == 1
        assert ("figure_label_unassigned: page 2, 1 raster placement(s) "
                "(largest cover 25%), no same-page caption") in res["warnings"]
        assert not any("adjacent_pointer" in w for w in res["warnings"])

    def test_two_separated_regions_refuse_by_name(self, tmp_path):
        pdf = self._pdf(tmp_path, [((72, 72, 372, 372), _png(_texture(31)), {}),
                                   ((72, 450, 372, 750), _png(_texture(32)), {})])
        res = self._run(pdf, tmp_path, adjacent_caption_labels=True)
        pls = list(_placements_by_bbox(res).values())
        assert [pl["figure_label"] for pl in pls] == [None, None]
        assert [pl["label_basis"] for pl in pls] == [None, None]
        amb = [w for w in res["warnings"] if w.startswith("adjacent_pointer_ambiguous")]
        assert len(amb) == 1 and "2 candidate figure region(s)" in amb[0], res["warnings"]
        assert res["n_pages_unlabelled"] == 1
        assert any(w.startswith("figure_label_unassigned: page 2, 2 raster")
                   for w in res["warnings"])

    def test_two_pointer_labels_on_the_next_page_refuse_by_name(self, tmp_path):
        pdf = _make_pdf(tmp_path / "adj.pdf",
                        [[], [(self.BIG, _png(_texture(31)), {})], []])
        pdf = _with_text(pdf, 2, (72, 100), "(see figure on previous page) Figure 3. A.")
        pdf = _with_text(pdf, 2, (72, 300), "(see figure on previous page) Figure 4. B.")
        res = self._run(pdf, tmp_path, adjacent_caption_labels=True)
        [pl] = list(_placements_by_bbox(res).values())
        assert pl["figure_label"] is None
        assert any("adjacent_pointer_ambiguous" in w and "Figure 3, Figure 4" in w
                   for w in res["warnings"]), res["warnings"]

    def test_sub_panels_a_gutter_apart_are_one_candidate_region(self, tmp_path):
        pdf = self._pdf(tmp_path, [((72, 72, 272, 272), _png(_texture(31)), {}),
                                   ((282, 72, 482, 272), _png(_texture(32)), {})])
        res = self._run(pdf, tmp_path, adjacent_caption_labels=True)
        pls = list(_placements_by_bbox(res).values())
        assert [(pl["figure_label"], pl["label_basis"]) for pl in pls] == \
            [("Figure 3", "adjacent_page_pointer")] * 2

    def test_a_legend_pointer_points_the_other_way_and_licenses_nothing(self, tmp_path):
        """"(see legend on previous page)" means the ARTWORK is here and the
        legend behind it: the previous page gets no label from it."""
        pdf = self._pdf(tmp_path, [(self.BIG, _png(_texture(31)), {})],
                        pointer="(see legend on previous page) Figure 3. Nope.")
        res = self._run(pdf, tmp_path, adjacent_caption_labels=True)
        [pl] = list(_placements_by_bbox(res).values())
        assert pl["figure_label"] is None
        assert res["n_pages_unlabelled"] == 1

    def test_a_small_unlabelled_raster_is_not_an_unlabelled_page(self, tmp_path):
        pdf = self._pdf(tmp_path, [((72, 72, 172, 172), _png(_texture(31)), {})])
        res = self._run(pdf, tmp_path)
        assert res["n_pages_unlabelled"] == 0
        assert not any(w.startswith("figure_label_unassigned") for w in res["warnings"])

    def test_the_flag_off_labels_are_byte_identical_on_a_synthetic_fixture(self, tmp_path):
        figs = [{"page": 2, "bbox": [60, 60, 480, 400], "label": "Figure 1"}]
        pdf = self._pdf(tmp_path, [(self.BIG, _png(_texture(31)), {}),
                                   ((72, 500, 172, 600), _png(_texture(32)), {})])
        a = P.extract_panels(pdf, out_dir=tmp_path / "a", figures_result=figs)
        b = P.extract_panels(pdf, out_dir=tmp_path / "b", figures_result=figs,
                             adjacent_caption_labels=False)
        key = lambda r: [(pan["panel_id"], pl["page"], tuple(pl["bbox"]), pl["figure_label"])
                         for pan in r["panels"] for pl in pan["placements"]]
        assert key(a) == key(b)
        assert {pl["label_basis"] for pan in a["panels"] for pl in pan["placements"]} \
            <= P.LABEL_BASES | {None}

    @pytest.mark.skipif(not SMOKE_PRESENT, reason=SMOKE_SKIP_REASON)
    def test_the_flag_off_labels_are_byte_identical_on_the_smoke_paper(self, tmp_path):
        """Pinned on a real paper: with the kwarg at its default, every
        placement's `figure_label` is what the containment rule gave before
        `label_basis` existed; only the new key is added."""
        from metascience_observatory_image_analysis.extraction.figures import extract_figures
        figs = extract_figures(SMOKE_PDF, out_dir=tmp_path / "figmap", render_pages=False)
        a = P.extract_panels(SMOKE_PDF, out_dir=tmp_path / "a", figures_result=figs)
        b = P.extract_panels(SMOKE_PDF, out_dir=tmp_path / "b", figures_result=figs,
                             adjacent_caption_labels=False)
        rows_a = [(pan["panel_id"], pl["page"], tuple(pl["bbox"]), pl["figure_label"])
                  for pan in a["panels"] for pl in pan["placements"]]
        rows_b = [(pan["panel_id"], pl["page"], tuple(pl["bbox"]), pl["figure_label"])
                  for pan in b["panels"] for pl in pan["placements"]]
        assert rows_a == rows_b and rows_a
        bases = {pl["label_basis"] for pan in a["panels"] for pl in pan["placements"]}
        assert bases <= P.LABEL_BASES | {None}
        assert all((pl["figure_label"] is None) == (pl["label_basis"] is None)
                   for pan in a["panels"] for pl in pan["placements"])
        assert "n_pages_unlabelled" in a

    def test_crops_inherit_the_parents_label_with_the_inherited_basis(self):
        parent = {"paper_id": "p", "panel_id": "xref9", "source": "p.pdf",
                  "placements": [{"page": 2, "bbox": [72, 72, 472, 372],
                                  "figure_label": "Figure 3",
                                  "label_basis": "adjacent_page_pointer"},
                                 {"page": 5, "bbox": [72, 72, 472, 372],
                                  "figure_label": None, "label_basis": None}]}
        gray = _texture(41, 128, 128)
        seg = {"boxes": [(0, 0, 60, 128), (68, 0, 128, 128)],
               "segmentation_uncertain": False, "reason": ""}
        recs = P.segment_panel(parent, gray, seg=seg)
        assert len(recs) == 2
        for rec in recs:
            assert [(pl["figure_label"], pl["label_basis"]) for pl in rec["placements"]] == \
                [("Figure 3", "inherited"), (None, None)]


# ---------------------------------------------------------------------------
# Corpus smoke: the verified facts of the smoke paper
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SMOKE_PRESENT, reason=SMOKE_SKIP_REASON)
class TestCorpusSmoke:
    def test_the_smoke_paper_facts_hold(self, tmp_path):
        """10.1007--s004010051012, measured this session: 22 embedded rasters,
        7 stencil masks, no duplicate streams, and the 9 Fig. 3 confocal
        micrographs as separate original JPEGs (xrefs 22-30, entropies
        5.7-6.9) placed on page 4."""
        res = P.extract_panels(SMOKE_PDF, out_dir=tmp_path / "panels")
        assert res["success"] is True
        assert res["n_panels"] == 22
        assert res["n_skipped"]["stencil"] == 7
        shas = [pan["content_sha256"] for pan in res["panels"]
                if pan["content_sha256"]]
        assert len(shas) == 22
        assert len(set(shas)) == 22            # no duplicate streams
        page4 = [pan for pan in res["panels"] if pan["skip_reason"] is None
                 and any(pl["page"] == 4 for pl in pan["placements"])]
        assert len(page4) == 9
        parents = {pan["panel_id"]: pan for pan in res["panels"]}
        for pan in page4:
            # The PDF clips narrow borders: compare the visible pixels, while
            # retaining the original JPEG and exact parent crop coordinates.
            parent = parents[pan["parent_panel_id"]]
            assert parent["ext"] == "jpeg"
            assert 22 <= parent["xref"] <= 30
            assert pan["ext"] == "png"
            assert pan["acquisition"] == P.CROP_SEGMENT
            assert 5.5 < pan["entropy_bits"] < 7.0


# ---------------------------------------------------------------------------
# Tile reassembly (`reassemble_tiles=True`): a sliced photograph becomes one
# `tile_composite`; flush-but-distinct images do not
# ---------------------------------------------------------------------------


def _smooth_texture(seed: int, h: int = 256, w: int = 256, cells: int = 16) -> np.ndarray:
    """Bilinear zoom of a random `cells x cells` grid: row-to-row drift is
    small and continuous, so a true slice scores a seam ratio well under 1
    and a seam between two DIFFERENT textures scores well over 1. The
    block-constant `_texture` cannot serve here: a slice on a block boundary
    looks discontinuous and a slice inside a block is undecidable (both
    differences are zero)."""
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(cells, cells)).astype(np.float64)
    out = zoom(grid, (h / cells, w / cells), order=1)
    return np.clip(out, 0, 255).astype(np.uint8)


def _strips_pdf(path: Path, photo: np.ndarray, n: int, x0: float = 100.0,
                y0: float = 100.0, extra=None) -> Path:
    """`photo` cut into `n` horizontal strips placed flush at 1 px/pt."""
    h, w = photo.shape
    step = h // n
    inserts = []
    for i in range(n):
        band = photo[i * step:(i + 1) * step if i < n - 1 else h]
        y = y0 + i * step
        inserts.append(((x0, y, x0 + w, y + band.shape[0]), _png(band),
                        {"keep_proportion": False}))
    inserts.extend(extra or [])
    return _make_pdf(path, [inserts])


class TestTileReassembly:
    def test_a_sliced_photo_below_the_tiny_gate_comes_back_as_one_composite(self, tmp_path):
        """The Springer 1998 shape (measured 2026-09-11): 38 strips of
        390x21 px, every one `tiny`, so `_classify_tiles` never saw the
        group and the figure contributed nothing. With the flag the strips
        become ONE panel whose pixels are the photograph, exactly."""
        photo = _smooth_texture(41)
        pdf = _strips_pdf(tmp_path / "sliced.pdf", photo, 8)      # 32-px strips
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        comps = [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert len(comps) == 1
        c = comps[0]
        assert c["panel_id"] == "tile_p1_g1"
        assert (c["width"], c["height"]) == (256, 256)
        assert c["content_sha256"] == "" and c["xref"] is None
        assert c["skip_reason"] is None
        assert sorted(c["member_panel_ids"]) == sorted(
            p["panel_id"] for p in res["panels"] if p["acquisition"] == P.EMBEDDED_STREAM)
        assert c["n_members"] == 8 and c["n_seams"] == 7
        assert c["seam_ratio_median"] < P._TILE_SEAM_MAX_RATIO
        import fitz
        pix = fitz.Pixmap(c["image_path"])
        back = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
        assert np.array_equal(back, photo), "composite pixels are not the photograph"
        assert c["phash"] == P.phash64(photo)
        assert c["placements"][0]["bbox"] == [100.0, 100.0, 356.0, 356.0]
        assert c["placements"][0]["visible"] is True
        # The strips are withheld as members of the composite, not left tiny.
        members = [p for p in res["panels"] if p["acquisition"] == P.EMBEDDED_STREAM]
        assert all(p["skip_reason"] == "tile_member" for p in members)
        assert all(any("reassembled into tile_p1_g1" in w for w in p["warnings"])
                   for p in members)
        assert res["n_skipped"]["tiny"] == 0
        assert res["n_skipped"]["tile_member"] == 8
        assert res["tile_reassembly"]["n_tile_composites"] == 1
        assert res["n_eligible"] == 1
        assert res["n_panels"] == 8, "stream counts are stream counts"

    def test_the_flag_off_is_inert(self, tmp_path):
        """Default output is byte-for-byte what it was: tiny strips, no
        composite, no new counters."""
        photo = _smooth_texture(41)
        pdf = _strips_pdf(tmp_path / "sliced.pdf", photo, 8)
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert not [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert res["n_skipped"]["tiny"] == 8 and res["n_eligible"] == 0
        assert "tile_reassembly" not in res and "tile_composite_full_page" not in res["n_skipped"]
        assert not list((tmp_path / "panels").glob("tile_*.png"))

    def test_flush_but_different_images_are_not_pasted_together(self, tmp_path):
        """A column of distinct blot strips laid edge to edge fills its
        rectangle exactly like a sliced photo. The pixels say otherwise:
        nothing continues across the seams. The group is named, its ratio
        recorded, and the members' eligibility is exactly what it was."""
        a, b, c = (_smooth_texture(s, h=86, w=256) for s in (1, 2, 3))
        pdf = _make_pdf(tmp_path / "stack.pdf", [[
            ((100, 100, 356, 186), _png(a), {"keep_proportion": False}),
            ((100, 186, 356, 272), _png(b), {"keep_proportion": False}),
            ((100, 272, 356, 358), _png(c), {"keep_proportion": False}),
        ]])
        off = P.extract_panels(pdf, out_dir=tmp_path / "off")
        res = P.extract_panels(pdf, out_dir=tmp_path / "on", reassemble_tiles=True)
        assert not [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert res["tile_reassembly"]["n_tile_groups_discontinuous"] == 1
        assert res["tile_reassembly"]["n_tile_composites"] == 0
        assert [p["skip_reason"] for p in res["panels"]] == \
            [p["skip_reason"] for p in off["panels"]] == ["tile_member"] * 3
        notes = [w for p in res["panels"] for w in p["warnings"]
                 if w.startswith("tile_group_discontinuous")]
        assert len(notes) == 3
        import re
        ratio = float(re.search(r"median=([\d.]+)", notes[0]).group(1))
        assert ratio > P._TILE_SEAM_MAX_RATIO
        assert not list((tmp_path / "on").glob("tile_*.png"))

    def test_a_guttered_grid_is_still_two_panels(self, tmp_path):
        tex_a = _texture(9, h=100, w=400, block=4)
        tex_b = _texture(10, h=100, w=400, block=4)
        pdf = _make_pdf(tmp_path / "gutter.pdf", [[
            ((100, 100, 500, 200), _png(tex_a), {"keep_proportion": False}),
            ((100, 212, 500, 312), _png(tex_b), {"keep_proportion": False})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        assert res["n_eligible"] == 2
        assert res["tile_reassembly"]["n_tile_composites"] == 0
        assert not res["tile_reassembly"]["tile_groups_refused"]
        assert all(p["skip_reason"] is None for p in res["panels"])

    def test_a_rotated_member_refuses_the_group_by_name(self, tmp_path):
        photo = _smooth_texture(7)
        h, w = photo.shape
        bands = [photo[i * 64:(i + 1) * 64] for i in range(4)]
        inserts = []
        for i, band in enumerate(bands):
            kw = {"keep_proportion": False}
            if i == 2:
                kw["rotate"] = 90
            inserts.append(((100, 100 + i * 64, 356, 164 + i * 64), _png(band), kw))
        pdf = _make_pdf(tmp_path / "rot.pdf", [inserts])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        assert not [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert res["tile_reassembly"]["tile_groups_refused"] == {"rotated_or_mirrored_member": 1}
        assert all(any("tile_group_refused:rotated_or_mirrored_member" in w
                       for w in p["warnings"]) for p in res["panels"])
        assert not list((tmp_path / "panels").glob("tile_*.png"))

    def test_a_scale_mismatch_refuses_the_group(self, tmp_path):
        photo = _smooth_texture(8)
        bands = [photo[i * 64:(i + 1) * 64] for i in range(4)]
        inserts, y = [], 100.0
        for i, band in enumerate(bands):
            hh = 64 * (1.05 if i == 1 else 1.0)       # one strip 5% taller on the page
            inserts.append(((100, y, 356, y + hh), _png(band), {"keep_proportion": False}))
            y += hh
        pdf = _make_pdf(tmp_path / "scale.pdf", [inserts])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        assert res["tile_reassembly"]["tile_groups_refused"] == {"scale_mismatch": 1}
        assert not list((tmp_path / "panels").glob("tile_*.png"))

    def test_overlapping_placements_refuse_the_group(self, tmp_path, monkeypatch):
        """`_fill_fraction` SUMS areas, so a stream painted over another
        still 'fills' the rectangle; the reassembly checks overlap itself.
        Since pdf_occurrences REVISION 4 a PROVABLY opaque cover hides what
        it covers (next test); this check is what remains for a visible
        cover whose opacity cannot be proven, simulated by switching
        occlusion off."""
        from metascience_observatory_image_analysis.image_forensics import pdf_occurrences
        monkeypatch.setattr(pdf_occurrences, "apply_occlusion", lambda draws, opaque: draws)
        photo = _smooth_texture(9)
        bands = [photo[i * 64:(i + 1) * 64] for i in range(4)]
        inserts = [((100, 100 + i * 64, 356, 164 + i * 64), _png(b), {"keep_proportion": False})
                   for i, b in enumerate(bands)]
        inserts.append(((100, 164, 356, 228), _png(_smooth_texture(10, h=64)),
                        {"keep_proportion": False}))   # painted over band 1
        pdf = _make_pdf(tmp_path / "overlap.pdf", [inserts])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        assert res["tile_reassembly"]["tile_groups_refused"] == {"overlapping_placements": 1}

    def test_an_opaque_cover_hides_the_band_under_it(self, tmp_path):
        """pdf_occurrences REVISION 4: an OPAQUE stream painted over band 1
        hides it, so reassembly sees what a reader sees -- four flush
        strips whose pixels do not continue across the covered seam -- and
        refuses them as discontinuous; nothing is pasted together."""
        photo = _smooth_texture(9)
        bands = [photo[i * 64:(i + 1) * 64] for i in range(4)]
        inserts = [((100, 100 + i * 64, 356, 164 + i * 64), _png(b), {"keep_proportion": False})
                   for i, b in enumerate(bands)]
        inserts.append(((100, 164, 356, 228), _png(_smooth_texture(10, h=64)),
                        {"keep_proportion": False}))
        pdf = _make_pdf(tmp_path / "opaque.pdf", [inserts])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        covered = [p for p in res["panels"] if p["skip_reason"] == "never_displayed"]
        assert len(covered) == 1
        assert covered[0]["placements"][0]["visibility"] == "hidden"
        assert covered[0]["placements"][0]["occluded_by"]
        assert res["tile_reassembly"]["n_tile_composites"] == 0
        assert res["tile_reassembly"]["n_tile_groups_discontinuous"] == 1

    def test_page_wide_strips_are_a_scan_and_write_no_pixels(self, tmp_path):
        """The Masliah shape: a scanned sheet in 2550x102 px bands from
        x=0 to the page edge. Verdict recorded, no PNG built."""
        page_w = 612
        sheet = _smooth_texture(11, h=240, w=page_w)
        pdf = _strips_pdf(tmp_path / "scan.pdf", sheet, 10, x0=0.0, y0=0.0)
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        full = [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert len(full) == 1
        assert full[0]["skip_reason"] == "tile_composite_full_page"
        assert full[0]["image_path"] == "" and full[0]["phash"] is None
        assert full[0]["n_members"] == 10 and full[0]["page_width_frac"] == 1.0
        assert res["tile_reassembly"]["n_tile_groups_full_page"] == 1 and res["n_skipped"]["tile_composite_full_page"] == 1
        assert res["tile_reassembly"]["n_tile_composites"] == 0
        assert not list((tmp_path / "panels").glob("tile_*.png"))
        assert res["n_eligible"] == 0

    def test_a_refused_group_never_costs_an_eligible_panel_its_coverage(self, tmp_path):
        """A real 256x200 image with a DIFFERENT 256x16 sliver flush beneath
        it: grouped only because the sliver is tiny (`_classify_tiles` never
        saw it), the seam is discontinuous, and the image must stay exactly
        as eligible as it was."""
        big = _smooth_texture(12, h=200, w=256)
        sliver = _smooth_texture(13, h=16, w=256)
        pdf = _make_pdf(tmp_path / "sliver.pdf", [[
            ((100, 100, 356, 300), _png(big), {"keep_proportion": False}),
            ((100, 300, 356, 316), _png(sliver), {"keep_proportion": False})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", reassemble_tiles=True)
        streams = [p for p in res["panels"] if p["acquisition"] == P.EMBEDDED_STREAM]
        big_rec = max(streams, key=lambda p: p["height"])
        assert big_rec["skip_reason"] is None
        assert res["n_eligible"] == 1
        assert res["tile_reassembly"]["n_tile_groups_discontinuous"] == 1
        assert not [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]

    def test_a_reassembled_montage_is_segmented_like_any_other(self, tmp_path):
        """2x2 quadrants with white gutters, sliced into 60-px strips: with
        both flags on, the composite is split and its crops re-crop from the
        composite PNG through the ordinary parent/crop_box path."""
        # 480 pt wide on a 612 pt page: a figure, not a page-wide scan.
        montage = np.full((480, 480), 255, dtype=np.uint8)
        for qi, (r, c) in enumerate(((10, 10), (10, 250), (250, 10), (250, 250))):
            montage[r:r + 220, c:c + 220] = _smooth_texture(20 + qi, h=220, w=220)
        pdf = _strips_pdf(tmp_path / "montage.pdf", montage, 8, x0=66.0, y0=96.0)
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels",
                               reassemble_tiles=True, segment_montages=True)
        comps = [p for p in res["panels"] if p["acquisition"] == P.TILE_COMPOSITE]
        assert len(comps) == 1 and comps[0]["skip_reason"] is None
        crops = [p for p in res["panels"] if p["acquisition"] == P.CROP_SEGMENT]
        assert len(crops) == 4
        assert {p["parent_panel_id"] for p in crops} == {"tile_p1_g1"}
        assert sorted(p["panel_id"] for p in crops) == [f"tile_p1_g1-seg{i}" for i in range(1, 5)]
        assert res["n_segments"] == 4
        assert res["n_eligible"] == 1, "the composite counts once; crops are segments"
        # A crop's pHash is the quadrant's, which is what the detector compares.
        import fitz
        pix = fitz.Pixmap(comps[0]["image_path"])
        back = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
        for crop in crops:
            r0, c0, r1, c1 = crop["crop_box"]
            assert crop["phash"] == P.phash64(back[r0:r1, c0:c1])


# ---------------------------------------------------------------------------
# Harvest hygiene (Phase 6, 2026-09-14): raw-stream proof, inline images,
# named decode failures, opt-in stencil artwork, alias xrefs
# ---------------------------------------------------------------------------


def _hand_built_pdf(path: Path, xobjects: list, content: bytes,
                    extra_content: bytes = b"") -> Path:
    """One page whose resources and content stream are written BY HAND.

    `xobjects`: (name, object_dict_without_Length, stream_bytes, compress,
    filter_or_None). `insert_image` cannot author an `/ImageMask`, a junk
    JBIG2 stream, or an inline image, so these fixtures go through
    `get_new_xref` + `update_object` + `update_stream` (measured: with
    `compress=0` `update_stream` drops the dict's `/Filter`, so it is set
    again afterwards with `xref_set_key`).
    """
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    names = []
    for name, obj, stream, compress, filt in xobjects:
        x = doc.get_new_xref()
        doc.update_object(x, obj)
        doc.update_stream(x, stream, compress=compress)
        if filt:
            doc.xref_set_key(x, "Filter", f"/{filt}")
        names.append(f"/{name} {x} 0 R")
    doc.xref_set_key(page.xref, "Resources", "<</XObject <<" + " ".join(names) + ">> >>")
    c = doc.get_new_xref()
    doc.update_object(c, "<<>>")
    doc.update_stream(c, content + extra_content)
    doc.xref_set_key(page.xref, "Contents", f"{c} 0 R")
    doc.save(path)
    doc.close()
    return path


def _mask_xobject(name: str, side: int, decode: str | None = None):
    """A 1-bit `/ImageMask true` XObject: a painted square (bit 0 paints
    under the default Decode) in the middle of an unpainted field."""
    bits = np.ones((side, side), dtype=np.uint8)
    lo, hi = side // 7, side - side // 7
    bits[lo:hi, lo:hi] = 0
    rows = np.packbits(bits, axis=1).tobytes()
    dec = f"/Decode [{decode}]" if decode else ""
    return (name, f"<</Type/XObject/Subtype/Image/Width {side}/Height {side}"
                  f"/ImageMask true/BitsPerComponent 1{dec}>>", rows, 1, None)


def _junk_xobject(name: str, filt: str, bpc: int = 8):
    return (name, f"<</Type/XObject/Subtype/Image/Width 300/Height 300"
                  f"/ColorSpace/DeviceGray/BitsPerComponent {bpc}>>",
            b"junk" * 50, 0, filt)


INLINE_IMAGE = (b"\nq 100 0 0 100 50 400 cm BI /W 2 /H 2 /CS /G /BPC 8 ID "
                b"\x00\xff\xff\x00 EI Q\n")


class TestRawStreamProof:
    def test_jpeg_passes_through_and_png_is_repacked(self, tmp_path):
        """The proof says what `content_sha256` is a hash OF: for a DCT
        stream it is the xref stream itself; for a Flate PNG it is
        PyMuPDF's repack, and the record says so."""
        gray = _texture(41)
        jpg = fitz.Pixmap(fitz.csGRAY, 128, 128, gray.tobytes(), 0).tobytes("jpg")
        pdf = _make_pdf(tmp_path / "p.pdf", [
            [((50, 50, 250, 250), _png(_texture(42)), {}),
             ((300, 50, 500, 250), jpg, {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        by_ext = {p["ext"]: p for p in res["panels"]}
        assert set(by_ext) == {"png", "jpeg"}
        j, g = by_ext["jpeg"], by_ext["png"]
        assert j["passthrough"] is True
        assert j["stream_filter"] == "DCTDecode"
        assert j["raw_stream_sha256"] == j["content_sha256"]
        assert not any("repacked" in w for w in j["warnings"])
        assert g["passthrough"] is False
        assert g["raw_stream_sha256"] and g["raw_stream_sha256"] != g["content_sha256"]
        assert any(w.endswith("repacked-to-png") for w in g["warnings"])
        # Unchanged semantics: content_sha256 is still the sha256 of what
        # extract_image returns, which is what furniture sets key on.
        with fitz.open(pdf) as doc:
            assert g["content_sha256"] == hashlib.sha256(
                doc.extract_image(g["xref"])["image"]).hexdigest()
            assert g["raw_stream_sha256"] == hashlib.sha256(
                doc.xref_stream_raw(g["xref"])).hexdigest()

    def test_the_proof_fields_reach_as_dict(self):
        d = P.Panel(paper_id="p", panel_id="xref1", source="s",
                    acquisition=P.EMBEDDED_STREAM).as_dict()
        for key in ("raw_stream_sha256", "passthrough", "stream_filter", "alias_xrefs"):
            assert key in d


class TestInlineImages:
    def test_an_inline_image_is_counted_and_named_per_page(self, tmp_path):
        pdf = _hand_built_pdf(tmp_path / "inline.pdf", [], b"", INLINE_IMAGE)
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["success"] is True
        assert res["n_panels"] == 0
        assert res["n_skipped"]["inline_image"] == 1
        assert ("1 inline (BI/ID/EI) image(s) on page 1 not harvested: "
                "no xref, no stream identity") in res["warnings"]

    def test_a_pdf_without_inline_images_counts_zero_by_name(self, tmp_path):
        pdf = _make_pdf(tmp_path / "p.pdf", [[((50, 50, 250, 250), _png(_texture(1)), {})]])
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_skipped"]["inline_image"] == 0
        assert not any("inline" in w for w in res["warnings"])


class TestNamedDecodeFailures:
    def test_a_jbig2_stream_that_cannot_decode_names_its_filter(self, tmp_path):
        """MEASURED on PyMuPDF 1.27.2: neither `extract_image` nor
        `fitz.Pixmap` raises on junk JBIG2 -- an all-zero bitmap comes back
        and the failure sits in the MuPDF warning store. The panel must not
        carry a pHash of nothing."""
        pdf = _hand_built_pdf(tmp_path / "jbig2.pdf",
                              [_junk_xobject("Jb", "JBIG2Decode", bpc=1)],
                              b"q 200 0 0 200 100 100 cm /Jb Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_panels"] == 1
        pan = res["panels"][0]
        assert pan["stream_filter"] == "JBIG2Decode"
        assert "JBIG2Decode" in pan["decode_caveat"]
        assert "cannot complete jbig2 image" in pan["decode_caveat"]
        assert pan["skip_reason"] == "undecodable"
        assert pan["phash"] is None and pan["image_path"] == ""
        assert pan["content_sha256"]            # the record keeps its identity
        assert res["n_skipped"]["decode_errors_JBIG2Decode"] == 1
        assert "undecoded_JBIG2Decode" not in res["n_skipped"], "that key is the raising case"
        assert res["n_skipped"]["undecodable"] == 1

    def test_a_jpx_stream_that_raises_names_its_filter(self, tmp_path):
        pdf = _hand_built_pdf(tmp_path / "jpx.pdf",
                              [_junk_xobject("Jx", "JPXDecode")],
                              b"q 200 0 0 200 100 100 cm /Jx Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        pan = res["panels"][0]
        assert pan["skip_reason"] == "undecodable"
        assert pan["decode_caveat"].startswith("JPXDecode stream")
        assert res["n_skipped"]["undecoded_JPXDecode"] == 1
        assert res["n_skipped"]["undecodable"] == 1

    def test_a_garbage_ccitt_stream_is_withheld_not_compared(self, tmp_path):
        """MuPDF returns garbage pixels after "overflow in 1d faxd" without
        raising; a match on them would be manufactured, so the panel is
        `undecodable`, counted by filter under the NON-raising key."""
        pdf = _hand_built_pdf(tmp_path / "ccitt.pdf",
                              [_junk_xobject("Cf", "CCITTFaxDecode")],
                              b"q 200 0 0 200 100 100 cm /Cf Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        pan = res["panels"][0]
        assert pan["stream_filter"] == "CCITTFaxDecode"
        assert pan["skip_reason"] == "undecodable"
        assert pan["phash"] is None and pan["image_path"] == ""
        assert not list((tmp_path / "panels").glob("*.png"))
        assert pan["decode_caveat"].startswith("CCITTFaxDecode stream")
        assert "overflow in 1d faxd" in pan["decode_caveat"]
        assert res["n_skipped"]["decode_errors_CCITTFaxDecode"] == 1
        assert res["n_skipped"]["undecodable"] == 1
        assert "undecoded_CCITTFaxDecode" not in res["n_skipped"]
        assert res["n_eligible"] == 0

    def test_filter_codec_reads_a_chain(self):
        assert P._filter_codec("[/FlateDecode /DCTDecode]") == "DCTDecode"
        assert P._filter_codec("DCTDecode") == "DCTDecode"
        assert P._filter_codec("") == "unfiltered"


class TestStencilArt:
    def test_off_by_default_a_figure_sized_mask_stays_stencil(self, tmp_path):
        pdf = _hand_built_pdf(tmp_path / "mask.pdf", [_mask_xobject("ImM", 700)],
                              b"q 0 0 1 rg 300 0 0 300 50 50 cm /ImM Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels")
        assert res["n_skipped"]["stencil"] == 1
        assert "stencil_art" not in res["n_skipped"]
        pan = res["panels"][0]
        assert pan["skip_reason"] == "stencil"
        assert pan["acquisition"] == P.EMBEDDED_STREAM
        assert pan["phash"] is None and pan["width"] == 0
        assert res["n_eligible"] == 0

    def test_opt_in_harvests_the_mask_as_grey_artwork(self, tmp_path):
        pdf = _hand_built_pdf(tmp_path / "mask.pdf", [_mask_xobject("ImM", 700)],
                              b"q 0 0 1 rg 300 0 0 300 50 50 cm /ImM Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", stencil_art=True)
        assert res["n_skipped"]["stencil"] == 0
        assert res["n_skipped"]["stencil_art"] == 1
        pan = res["panels"][0]
        assert pan["acquisition"] == P.STENCIL_ART
        assert P.STENCIL_ART not in P.ORIGINAL_BYTES
        assert (pan["width"], pan["height"]) == (700, 700)
        assert pan["colorspace"] == "ImageMask"
        assert pan["phash"] and pan["rendered_pixel_sha256"]
        assert pan["entropy_bits"] <= 1.0, "a bilevel image carries at most one bit"
        assert ("1-bit stencil harvested as artwork (stencil_art); "
                "perceptual/keypoint tiers only") in pan["warnings"]
        pix = fitz.Pixmap(pan["image_path"])
        back = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
        assert back[350, 350] == 0 and back[5, 5] == 255, "ink 0, paper 255"
        # The stencil's byte identity is unchanged from the default run.
        off = P.extract_panels(pdf, out_dir=tmp_path / "panels_off")["panels"][0]
        assert off["content_sha256"] == pan["content_sha256"]
        assert off["raw_stream_sha256"] == pan["raw_stream_sha256"]
        # The mask is drawn as `fill_image_mask`; pdf_occurrences REVISION 2
        # inventories it, so the placement resolves and the panel is
        # ELIGIBLE (before that revision the page count-mismatched and it
        # was withheld `visibility_unresolved`).
        assert pan["skip_reason"] is None
        assert pan["n_visible_placements"] == 1
        assert [round(v) for v in pan["placements"][0]["bbox"]] == [50, 442, 350, 742]
        assert res["n_eligible"] == 1

    def test_decode_array_polarity_is_applied_by_mupdf(self, tmp_path):
        """`/Decode [1 0]` inverts which bit paints; the rendered artwork
        must still put ink where the PDF paints."""
        pdf = _hand_built_pdf(tmp_path / "mask.pdf", [_mask_xobject("ImM", 700, decode="1 0")],
                              b"q 0 0 1 rg 300 0 0 300 50 50 cm /ImM Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", stencil_art=True)
        pix = fitz.Pixmap(res["panels"][0]["image_path"])
        back = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
        assert back[350, 350] == 255 and back[5, 5] == 0

    def test_a_small_mask_stays_stencil_even_when_opted_in(self, tmp_path):
        pdf = _hand_built_pdf(tmp_path / "mask.pdf", [_mask_xobject("ImM", 200)],
                              b"q 0 0 1 rg 100 0 0 100 50 50 cm /ImM Do Q")
        res = P.extract_panels(pdf, out_dir=tmp_path / "panels", stencil_art=True)
        assert res["n_skipped"]["stencil"] == 1
        assert res["n_skipped"]["stencil_art"] == 0
        assert res["panels"][0]["skip_reason"] == "stencil"


class TestAliasXrefs:
    def test_the_canonical_panel_names_the_xrefs_it_absorbed(self, tmp_path):
        """`insert_image` dedupes identical bytes into ONE xref, so the
        second object is authored by hand: the same dict and the same raw
        stream under a new object number, placed on a second page."""
        pdf = _make_pdf(tmp_path / "alias.pdf",
                        [[((50, 50, 250, 250), _png(_texture(7)), {})]])
        doc = fitz.open(pdf)
        old = doc[0].get_images(full=True)[0][0]
        new = doc.get_new_xref()
        doc.update_object(new, doc.xref_object(old))
        doc.update_stream(new, doc.xref_stream_raw(old), compress=0)
        kind, filt = doc.xref_get_key(old, "Filter")
        if kind == "name":
            doc.xref_set_key(new, "Filter", filt)
        page2 = doc.new_page(width=612, height=792)
        doc.xref_set_key(page2.xref, "Resources", f"<</XObject <</Im9 {new} 0 R>> >>")
        c = doc.get_new_xref()
        doc.update_object(c, "<<>>")
        doc.update_stream(c, b"q 200 0 0 200 50 50 cm /Im9 Do Q")
        doc.xref_set_key(page2.xref, "Contents", f"{c} 0 R")
        doc.save(tmp_path / "alias2.pdf")
        doc.close()
        with fitz.open(tmp_path / "alias2.pdf") as chk:
            assert chk.xref_stream_raw(old) == chk.xref_stream_raw(new)
        res = P.extract_panels(tmp_path / "alias2.pdf", out_dir=tmp_path / "panels")
        assert res["n_panels"] == 2
        by_xref = {p["xref"]: p for p in res["panels"]}
        canon, alias = by_xref[old], by_xref[new]
        assert canon["skip_reason"] is None
        assert canon["alias_xrefs"] == [new]
        assert alias["skip_reason"] == "same_visible_occurrence"
        assert alias["alias_xrefs"] == []
        # Both visible draws live on the canonical record (unchanged).
        assert sorted(pl["page"] for pl in canon["placements"] if pl["visible"]) == [1, 2]
        assert canon["n_visible_placements"] == 2


class TestPanelImageResolver:
    """2026-10-01: every non-empty `image_path` in masliah_subset's panel
    indexes (3,012) points into a deleted `.analysis_runs/work/ar_*` copy.
    One resolver reads every spelling; an index can record a relative one."""

    def _paper(self, tmp_path):
        paper = tmp_path / "corpus" / "10.1--x"
        (paper / "panels").mkdir(parents=True)
        (paper / "panels" / "xref26.png").write_bytes(b"png")
        return paper

    def test_relative_path_resolves_against_the_paper(self, tmp_path):
        paper = self._paper(tmp_path)
        assert P.resolve_panel_image(paper, {"image_path": "panels/xref26.png"}) \
            == paper / "panels" / "xref26.png"

    def test_a_deleted_work_copy_path_is_re_rooted(self, tmp_path):
        paper = self._paper(tmp_path)
        stale = (tmp_path / "corpus" / ".analysis_runs" / "work" / "ar_1b83"
                 / "10.1--x" / "panels" / "xref26.png")
        assert P.resolve_panel_image(paper, {"image_path": str(stale),
                                             "panel_id": "nope"}) \
            == paper / "panels" / "xref26.png"

    def test_an_existing_absolute_path_wins(self, tmp_path):
        paper = self._paper(tmp_path)
        other = tmp_path / "elsewhere.png"
        other.write_bytes(b"png")
        assert P.resolve_panel_image(paper, {"image_path": str(other)}) == other

    def test_panel_id_is_the_last_resort_and_missing_is_none(self, tmp_path):
        paper = self._paper(tmp_path)
        assert P.resolve_panel_image(paper, {"image_path": "/gone/a.png",
                                             "panel_id": "xref26"}) \
            == paper / "panels" / "xref26.png"
        assert P.resolve_panel_image(paper, {"image_path": "/gone/10.1--x/panels/b.png",
                                             "panel_id": "xref7"}) is None
        assert P.resolve_panel_image(paper, {"panel_id": "media:a.docx/i.png"}) is None

    def test_relpath_for_the_index(self, tmp_path):
        paper = self._paper(tmp_path)
        assert P.panel_image_relpath(paper, paper / "panels" / "xref26.png") \
            == "panels/xref26.png"
        assert P.panel_image_relpath(paper, tmp_path / "x.png") == ""
        assert P.panel_image_relpath(paper, "") == ""
