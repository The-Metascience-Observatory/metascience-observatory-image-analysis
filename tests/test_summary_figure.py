"""Text-free summary PNGs retain colour, boxes and separate context metadata."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from metascience_observatory_image_analysis.image_forensics.review_media import summary_figure
from metascience_observatory_image_analysis.image_review import (
    CACHE, SUMMARY_DIR, item_slug, summary_figure_for_item,
)


def _panel(path: Path, size=(320, 200), color=(120, 90, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _item(root: Path, *, kind="within", boxes=True, clone=False) -> dict:
    a_dir, b_dir = root / "paperA", root / "paperB"
    _panel(a_dir / "panels" / "xref9.png")
    _panel(b_dir / "panels" / "xref4.png", size=(280, 260), color=(60, 90, 120))
    ms: dict = {"n_inliers": 88}
    if clone:
        ms["regions"] = [{"role": "source", "bbox": [10, 10, 80, 60]},
                         {"role": "copy", "bbox": [150, 20, 220, 70]}]
    elif boxes:
        ms["inlier_box_a"] = [12, 14, 200, 150]
        ms["inlier_box_b"] = [30, 40, 250, 240]
    panels = [{"uid": "paperA:xref9", "paper_dir": "paperA",
               "image": "panels/xref9.png", "figure_label": "Figure 4"},
              {"uid": "paperB:xref4", "paper_dir": "paperB",
               "image": "panels/xref4.png", "figure_label": "Figure 1"}]
    if clone:
        panels = panels[:1]
    return {
        "id": ("within:paperA:IMGDUP-1" if kind == "within"
               else "cross:paperA:paperB:abc123def0"),
        "kind": kind,
        "detector_kind": "intra_panel_clone" if clone else "transformed_match",
        "sentence": "The same region appears in two figures captioned as "
                    "different treatment groups.",
        "papers": [{"dir": "paperA", "path": str(a_dir), "doi": "10.1/aaa"},
                   {"dir": "paperB", "path": str(b_dir), "doi": "10.1/bbb"}],
        "panels": panels,
        "measurements": ms,
    }


class TestTheSummaryIsOneImage:
    def test_within_item_renders_one_boxed_png(self, tmp_path):
        out = tmp_path / "out" / "summary.png"
        res = summary_figure(_item(tmp_path), out)
        assert res.get("png") == str(out) and out.exists()
        assert res["boxed"] is True
        with Image.open(out) as im:
            # both panels side by side, plus margins: wider than either alone
            assert im.width > 320 + 280
            assert im.height == 260 + 24    # panels and a small margin, no prose bands

    def test_cross_item_renders_without_any_manifest_exhibit(self, tmp_path):
        # Cross-paper items have never had a composite (`exhibit: None` in
        # the feed); this renderer is what gives them one.
        it = _item(tmp_path, kind="cross")
        for p in it["panels"]:      # cross sides carry their own paper_path
            p["paper_path"] = str(tmp_path / p["paper_dir"])
        it["papers"] = [{"dir": "paperA"}, {"dir": "paperB"}]  # no head paths
        res = summary_figure(it, tmp_path / "x.png")
        assert res.get("png") and Path(res["png"]).exists()

    def test_clone_item_draws_both_regions_on_one_panel(self, tmp_path):
        res = summary_figure(_item(tmp_path, clone=True), tmp_path / "c.png")
        assert res.get("png") and res["boxed"] is True

    def test_a_missing_panel_is_a_named_refusal_not_a_crash(self, tmp_path):
        it = _item(tmp_path)
        it["panels"][1]["image"] = "panels/never_written.png"
        res = summary_figure(it, tmp_path / "m.png")
        assert res.get("refusal") == "panel_missing"
        assert "B" in res["error"]
        assert not (tmp_path / "m.png").exists()

    def test_no_boxes_still_renders_and_says_so(self, tmp_path):
        # Same honesty rule as `_plain_pair`: unverified fit -> panels shown
        # plain, with the weaker claim stated, never a silent blank.
        res = summary_figure(_item(tmp_path, boxes=False), tmp_path / "p.png")
        assert res.get("png") and res["boxed"] is False

    def test_slug_is_filename_safe(self):
        assert "/" not in item_slug("cross:a/b:c:deadbeef00")
        assert item_slug("within:p:IMGDUP-3") == "within_p_IMGDUP-3"


class TestTheItemCache:
    def _seed(self, root: Path, monkeypatch) -> dict:
        it = _item(root)
        cache = root / CACHE
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"items": [it]}), encoding="utf-8")
        # Renderer cache tests receive an already-published feed. Publication
        # and source invalidation are exercised in test_mandatory_image_screening.
        from metascience_observatory_image_analysis import image_review
        monkeypatch.setattr(image_review, "read_cache", lambda root: {"items": [it]})
        return it

    def test_second_call_serves_the_cache(self, tmp_path, monkeypatch):
        it = self._seed(tmp_path, monkeypatch)
        first = summary_figure_for_item(tmp_path, it["id"])
        assert first.get("png") and first["cached"] is False
        again = summary_figure_for_item(tmp_path, it["id"])
        assert again["cached"] is True and again["png"] == first["png"]
        assert Path(first["png"]).is_relative_to(tmp_path / SUMMARY_DIR)

    def test_a_newer_panel_invalidates_the_cache(self, tmp_path, monkeypatch):
        it = self._seed(tmp_path, monkeypatch)
        first = summary_figure_for_item(tmp_path, it["id"])
        png = tmp_path / "paperA" / "panels" / "xref9.png"
        future = time.time() + 60
        import os
        os.utime(png, (future, future))
        res = summary_figure_for_item(tmp_path, it["id"])
        assert res["cached"] is False and res["png"] == first["png"]

    def test_updated_renderer_invalidates_legacy_text_summary(self, tmp_path, monkeypatch):
        import os
        from metascience_observatory_image_analysis.image_forensics import review_media
        item = self._seed(tmp_path, monkeypatch)
        first = summary_figure_for_item(tmp_path, item["id"])
        renderer = tmp_path / "renderer.py"
        renderer.write_text("updated renderer")
        stamp = Path(first["png"]).stat().st_mtime + 60
        os.utime(renderer, (stamp, stamp))
        monkeypatch.setattr(review_media, "__file__", str(renderer))
        result = summary_figure_for_item(tmp_path, item["id"])
        assert result["cached"] is False

    def test_unknown_item_is_an_error_sentence(self, tmp_path, monkeypatch):
        self._seed(tmp_path, monkeypatch)
        res = summary_figure_for_item(tmp_path, "within:nobody:IMGDUP-9")
        assert "no such image item" in (res.get("error") or "")


class TestTheControlFooter:
    def _png_text_has(self, out, needle):
        # Historical footer metadata stays available outside the raster.
        return needle in out.get("footer", "")

    def test_unmeasured_says_the_box_is_keypoint_agreement_and_no_control(self, tmp_path):
        item = _item(tmp_path)
        out = summary_figure(item, tmp_path / "s.png")
        assert out["boxed"] is True
        assert "not been compared against an unaligned control" in out["footer"]

    def test_measured_failed_keeps_the_box_and_says_why(self, tmp_path):
        from metascience_observatory_image_analysis.image_forensics import match_control as MC
        item = _item(tmp_path)
        blk = {"overlap_r": 0.9, "control_r": 0.89, "lift": 0.01, "agree_frac": 0.7,
               "agree_share": 0.6, "lift_in_blob": 0.01, "note": "", "code_sha": "x"}
        item["measurements"]["control"] = blk
        assert MC.gate_state(blk) == "failed"          # the fixture is a real failure
        out = summary_figure(item, tmp_path / "s.png")
        assert out["boxed"] is True
        assert MC.control_sentence(blk) in out["footer"]
        assert "not a duplication" in out["footer"]
        assert "was not verified" not in out["footer"]

    def test_measured_passed_prints_the_control_sentence(self, tmp_path):
        from metascience_observatory_image_analysis.image_forensics import match_control as MC
        item = _item(tmp_path)
        blk = {"overlap_r": 0.9, "control_r": 0.05, "lift": 0.85, "agree_frac": 0.8,
               "agree_share": 0.6, "lift_in_blob": 0.85, "note": "", "code_sha": "x"}
        item["measurements"]["control"] = blk
        assert MC.gate_state(blk) == "passed"
        out = summary_figure(item, tmp_path / "s.png")
        assert MC.control_sentence(blk) in out["footer"]
        assert "not a duplication" not in out["footer"]

    def test_no_box_still_says_the_fit_was_not_verified(self, tmp_path):
        out = summary_figure(_item(tmp_path, boxes=False), tmp_path / "s.png")
        assert out["boxed"] is False and "was not verified" in out["footer"]


class TestTextFreeSummary:
    def test_long_explanations_do_not_change_pixels(self, tmp_path):
        item = _item(tmp_path)
        first = summary_figure(item, tmp_path / 'a.png')
        item['sentence'] = 'A long explanation and control result. ' * 300
        item['panels'][0]['figure_label'] = 'Figure label ' * 100
        second = summary_figure(item, tmp_path / 'b.png')
        assert Path(first['png']).read_bytes() == Path(second['png']).read_bytes()
        assert first['footer'] != second['footer']

    def test_mirrored_box_is_on_the_as_printed_panel(self, tmp_path):
        from metascience_observatory_image_analysis.image_forensics.review_media import SUMMARY_BOX_B
        item = _item(tmp_path)
        item['measurements'].update(flip=True, inlier_box_b=[10, 10, 40, 40])
        out = summary_figure(item, tmp_path / 'flip.png')
        with Image.open(out['png']) as im:
            # B is 280px wide: [10,40] in flipped B is [240,270] as printed.
            bx = 12 + 320 + 18
            assert im.getpixel((bx + 240, 12 + 10)) == SUMMARY_BOX_B
            assert im.getpixel((bx + 10, 12 + 10)) == (60, 90, 120)
