"""The learned panel detector: our pre/post-processing, its refusals, and the
seams it plugs into. No model file is needed: the known-positive test builds a
tiny ONNX graph whose output is a constant detection tensor, so the REAL
onnxruntime path is exercised without the 564 MB export."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics import panel_detector as PD
from metascience_observatory_image_analysis.image_forensics import panels as P


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _raw(rows: list[tuple[float, float, float, float, float, list[float]]], nc: int) -> np.ndarray:
    """A [1, N, 5+nc] tensor from (cx, cy, w, h, obj, class scores) rows in
    letterbox pixels, padded with dead cells."""
    cells = []
    for cx, cy, w, h, obj, cls in rows:
        assert len(cls) == nc
        cells.append([cx, cy, w, h, obj] + list(cls))
    for _ in range(8):
        cells.append([0, 0, 0, 0, 0.0] + [0.0] * nc)
    return np.asarray([cells], dtype=np.float32)


def _constant_model(tmp_path, raw: np.ndarray, names: list[str] | None, size: int = 640):
    """Write an ONNX graph that ignores its input and returns `raw`."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(raw.shape))
    const = helper.make_node("Constant", [], ["output"], value=numpy_helper.from_array(raw, "raw"))
    # Consume the input so the graph is well formed; the result is discarded.
    shape = helper.make_node("Shape", ["images"], ["_shape"])
    graph = helper.make_graph([shape, const], "constant_panels", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    if names is not None:
        p = model.metadata_props.add(); p.key, p.value = "names", json.dumps(names)
        p = model.metadata_props.add(); p.key, p.value = "stride", "64"
    path = tmp_path / "const.onnx"
    onnx.save(model, str(path))
    return path


# ---------------------------------------------------------------------------
# probes and status
# ---------------------------------------------------------------------------

class TestStatus:
    def test_missing_onnxruntime_is_a_reason_not_a_raise(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        monkeypatch.setenv(PD.ENV_VAR, str(tmp_path / "x.onnx"))
        (tmp_path / "x.onnx").write_bytes(b"not a model")
        st = PD.panel_detector_status()
        assert st["available"] is False
        assert "onnxruntime" in st["reason"]
        assert st["install"]

    def test_unset_env_names_the_variable_and_the_flag(self, monkeypatch):
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        st = PD.panel_detector_status()
        assert st["available"] is False
        assert PD.ENV_VAR in st["reason"] and "--panel-detector-onnx" in st["reason"]
        assert st["weights_sha256"] == ""

    def test_missing_file_is_named(self, tmp_path):
        st = PD.panel_detector_status(tmp_path / "nope.onnx")
        assert st["available"] is False and "not found" in st["reason"]

    def test_engine_row_appears_in_panel_engine_status(self, monkeypatch):
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        st = P.panel_engine_status()
        row = next(e for e in st["engines"] if e["engine"] == "panel_detector")
        assert row["available"] is False
        assert st["learned_panel_detector_available"] is False
        assert "REFUSES" in row["cost_of_absence"]

    def test_engine_status_probes_the_model_the_run_was_given(
            self, monkeypatch, tmp_path):
        """A sweep passes `--panel-detector-onnx`; probing only the env var
        wrote "no model configured" into every status file beside
        `panel_detector.mode: learned` (2026-10-01)."""
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        model = tmp_path / "panel_detector.onnx"
        model.write_bytes(b"not really a model")
        row = next(e for e in P.panel_engine_status(model)["engines"]
                   if e["engine"] == "panel_detector")
        assert row["weights_path"] == str(model)
        assert "no panel-detector model configured" not in row["reason"]
        assert row["available"] == (PD._probe_onnxruntime() == "")


# ---------------------------------------------------------------------------
# pure numpy pieces
# ---------------------------------------------------------------------------

class TestGeometry:
    @pytest.mark.parametrize("shape", [(483, 1418), (2270, 1805), (640, 640), (100, 3000)])
    def test_letterbox_and_rescale_round_trip(self, shape):
        h, w = shape
        rgb = np.zeros((h, w, 3), np.uint8)
        canvas, r, left, top = PD.letterbox_square(rgb, 640)
        assert canvas.shape == (640, 640, 3)
        # a box in original pixels -> letterbox -> back
        box = np.array([[w * 0.1, h * 0.2, w * 0.6, h * 0.9]])
        lb = box * r + np.array([left, top, left, top])
        back = PD.rescale_boxes(lb, r, left, top, h, w)
        assert np.abs(back - np.rint(box)).max() <= 1

    def test_letterbox_pads_grey_and_centres(self):
        rgb = np.full((100, 400, 3), 255, np.uint8)
        canvas, r, left, top = PD.letterbox_square(rgb, 640)
        assert r == pytest.approx(1.6)
        assert left == 0 and 200 <= top <= 240
        assert int(canvas[0, 0, 0]) == PD.PAD_COLOR and int(canvas[320, 320, 0]) == 255


class TestDecode:
    def test_objectness_first_then_product_then_agnostic_nms(self):
        nc = 3
        raw = _raw([
            (100, 100, 50, 50, 0.9, [0.1, 0.9, 0.0]),   # conf .81 class 1
            (102, 101, 50, 50, 0.8, [0.9, 0.1, 0.0]),   # overlaps the first, OTHER class: suppressed (agnostic)
            (300, 300, 50, 50, 0.3, [1.0, 0.0, 0.0]),   # objectness below 0.4: gone before the product
            (500, 500, 50, 50, 0.9, [0.4, 0.4, 0.2]),   # product .36 < .4: gone
            (400, 100, 60, 60, 0.95, [0.0, 0.0, 0.99]), # kept, class 2
        ], nc)
        xyxy, conf, cls = PD.decode_raw(raw)
        assert len(xyxy) == 2
        assert sorted(cls.tolist()) == [1, 2]
        assert conf.max() == pytest.approx(0.95 * 0.99, abs=1e-4)

    def test_same_class_chain_merges_and_cross_class_does_not(self):
        xyxy = np.array([[0, 0, 100, 100], [50, 0, 150, 100], [100, 0, 200, 100],
                         [0, 0, 100, 100]], float)
        conf = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
        cls = np.array([0, 0, 0, 1])
        bx, cf, cl = PD.merge_same_class(xyxy, conf, cls)
        assert len(bx) == 2                       # A-B-C -> one, the class-1 box stays
        merged = bx[cl == 0][0]
        assert merged.tolist() == [0, 0, 200, 100]
        assert cf[cl == 0][0] == pytest.approx(0.7)  # the lower confidence survives

    def test_overlap_counter(self):
        assert PD.count_overlapping_pairs([(0, 0, 10, 10), (5, 5, 20, 20), (30, 30, 40, 40)]) == 1
        assert PD.count_overlapping_pairs([(0, 0, 10, 10), (10, 0, 20, 10)]) == 0  # touching edges


# ---------------------------------------------------------------------------
# detect_panels through the REAL onnxruntime path
# ---------------------------------------------------------------------------

def _two_box_raw(nc=2):
    # letterbox space for a 1000x1000 image (r = .64, no pad): boxes at
    # (100..400, 100..400) and (600..900, 100..400) in original pixels.
    return _raw([
        (250 * .64, 250 * .64, 300 * .64, 300 * .64, 0.95, [0.1, 0.9]),
        (750 * .64, 250 * .64, 300 * .64, 300 * .64, 0.95, [0.9, 0.1]),
    ], nc)


class TestDetect:
    def test_known_positive_two_boxes_in_row_col_convention(self, tmp_path):
        pytest.importorskip("onnxruntime")
        path = _constant_model(tmp_path, _two_box_raw(), ["Blots", "Graphs"])
        rgb = np.full((1000, 1000, 3), 200, np.uint8)
        det = PD.detect_panels(rgb, path)
        assert det["segmentation_uncertain"] is False
        assert det["segmenter"] == "learned"
        assert det["class_names"] == ["Blots", "Graphs"]      # from the file
        assert det["classes"] == ["Graphs", "Blots"]
        # (r0, c0, r1, c1): rows are Y, columns are X -- the swap this pins
        (r0, c0, r1, c1), (s0, t0, s1, t1) = det["boxes"]
        assert (r0, r1) == pytest.approx((100, 400), abs=1) and (c0, c1) == pytest.approx((100, 400), abs=1)
        assert (s0, s1) == pytest.approx((100, 400), abs=1) and (t0, t1) == pytest.approx((600, 900), abs=1)
        assert det["weights_sha256"] == PD.weights_sha256(path)
        assert det["model_id"].startswith("const.onnx:")
        assert det["n_overlapping_pairs"] == 0

    def test_a_model_without_class_names_is_refused_not_guessed(self, tmp_path):
        pytest.importorskip("onnxruntime")
        path = _constant_model(tmp_path, _two_box_raw(), None)
        det = PD.detect_panels(np.zeros((1000, 1000, 3), np.uint8), path)
        assert det["boxes"] == [] and det["segmentation_uncertain"] is True
        assert det.get("unavailable") is True
        assert "class names" in det["reason"]

    def test_one_covering_box_types_the_whole_panel(self, tmp_path):
        pytest.importorskip("onnxruntime")
        raw = _raw([(320, 320, 620, 620, 0.9, [0.05, 0.95])], 2)   # 97% of a 1000px square
        path = _constant_model(tmp_path, raw, ["Blots", "Graphs"])
        det = PD.detect_panels(np.zeros((1000, 1000, 3), np.uint8), path)
        assert det["boxes"] == [(0, 0, 1000, 1000)] and det["segmentation_uncertain"] is False
        assert det["classes"] == ["Graphs"]

    def test_one_small_box_does_not_type_the_whole_panel(self, tmp_path):
        pytest.importorskip("onnxruntime")
        raw = _raw([(320, 320, 200, 200, 0.9, [0.95, 0.05])], 2)   # ~10%
        path = _constant_model(tmp_path, raw, ["Blots", "Graphs"])
        det = PD.detect_panels(np.zeros((1000, 1000, 3), np.uint8), path)
        assert det["boxes"] == [(0, 0, 1000, 1000)] and det["classes"] == []
        assert len(det["detections"]) == 1

    def test_too_many_boxes_is_uncertain_not_a_split(self, tmp_path):
        pytest.importorskip("onnxruntime")
        rows = []
        n = PD.MAX_SUBPANELS + 1
        for i in range(n):
            x = 40 + (i % 8) * 75; y = 40 + (i // 8) * 70
            rows.append((x, y, 70, 65, 0.9, [1.0, 0.0]))
        path = _constant_model(tmp_path, _raw(rows, 2), ["A", "B"])
        det = PD.detect_panels(np.zeros((1000, 1000, 3), np.uint8), path)
        assert det["segmentation_uncertain"] is True and det["boxes"] == [(0, 0, 1000, 1000)]
        assert str(PD.MAX_SUBPANELS) in det["reason"]

    def test_bad_input_shape_is_uncertain_never_raises(self, tmp_path):
        pytest.importorskip("onnxruntime")
        path = _constant_model(tmp_path, _two_box_raw(), ["A", "B"])
        det = PD.detect_panels(np.zeros((10, 10), np.uint8), path)
        assert det["segmentation_uncertain"] is True and det["boxes"] == []

    def test_constants_that_must_match_panels(self):
        assert PD.MAX_SUBPANELS > P._SEG_MAX_SUBPANELS       # deliberately looser, see docstring
        assert PD.MIN_COVERAGE < P._SEG_MIN_COVERAGE

    def test_the_size_floor_is_no_longer_pinned_to_the_gutter_splitter(self):
        """These were pinned equal at 100 px, and they are not the same
        claim: the gutter's floor says "a BAND this narrow in a projection
        profile is not a panel", while this one judges a box the MODEL
        returned at confidence >= 0.4. The pin was tidiness, and it carried
        an absolute pixel count -- a statement about resolution, not about
        figures -- into the learned path. They agree again at 2,000 px."""
        assert PD.min_panel_side(2000, 1200) == P._SEG_MIN_PANEL_SIDE
        assert PD.min_panel_side(926, 809) < P._SEG_MIN_PANEL_SIDE


class TestTheSizeFloorFollowsTheFigure:
    """MEASURED 2026-09-14 on `10.1242/jcs.113191` Figure 2: the model returns
    17 detections at 0.96-0.97 confidence including all twelve micrographs,
    and an absolute 100 px floor kept five of them -- the bar charts. The
    micrographs are about 85 x 113 px in a 926 px figure, and one of the
    duplications PubPeer documents in that paper lies BETWEEN two of them, so
    the pair could not be formed at all. `docs/datasets/panels600.md` had
    measured the same ceiling on 4,888 annotated boxes (53.6% have a side
    under 100 px, 93.9% of Blots, median side 26 px) and asked for exactly
    this experiment.
    """

    def _grid(self, tmp_path, fig_h, fig_w, box_w, box_h, rows, cols, gap=14):
        """A `rows` x `cols` grid of `box_w` x `box_h` panels, expressed in
        the letterbox frame the model sees. The offsets come from
        `letterbox_square` itself rather than being recomputed here -- the
        module calls recomputing them a half-pixel bug waiting to happen, and
        a test that reimplements them tests its own arithmetic."""
        _canvas, r, left, top = PD.letterbox_square(
            np.zeros((fig_h, fig_w, 3), np.uint8))
        cells = []
        for j in range(rows):
            for i in range(cols):
                cx = (12 + (box_w + gap) * i + box_w / 2.0) * r + left
                cy = (12 + (box_h + gap) * j + box_h / 2.0) * r + top
                cells.append((cx, cy, box_w * r, box_h * r, 0.97, [1.0, 0.0]))
        return _constant_model(tmp_path, _raw(cells, 2), ["Microscopy", "Graphs"])

    def test_micrographs_under_100_px_are_kept_in_a_small_figure(self, tmp_path):
        """Figure 2's own shape: twelve 85 x 113 px micrographs in a
        926 x 809 px figure, six rows by two columns."""
        pytest.importorskip("onnxruntime")
        path = self._grid(tmp_path, 809, 926, 85, 113, rows=6, cols=2)
        det = PD.detect_panels(np.zeros((809, 926, 3), np.uint8), path)
        assert det["segmentation_uncertain"] is False, det.get("reason")
        assert len(det["boxes"]) == 12, (len(det["boxes"]), det.get("reason"))
        floor = PD.min_panel_side(809, 926)
        assert floor < P._SEG_MIN_PANEL_SIDE
        for y0, x0, y1, x1 in det["boxes"]:
            assert min(y1 - y0, x1 - x0) < P._SEG_MIN_PANEL_SIDE, (
                "the point of the test: these boxes are under the old floor")
            assert min(y1 - y0, x1 - x0) >= floor

    def test_a_thumbnail_does_not_yield_twenty_pixel_boxes(self, tmp_path):
        """The absolute bound is what stops the fraction reaching absurdity:
        on a 300 px thumbnail 5% is 15 px, so `MIN_PANEL_SIDE_PX` governs and
        22 px boxes are still refused. The figure comes back as one panel and
        the reason NAMES the floor."""
        pytest.importorskip("onnxruntime")
        assert PD.min_panel_side(300, 220) == PD.MIN_PANEL_SIDE_PX
        path = self._grid(tmp_path, 300, 220, 22, 20, rows=4, cols=4, gap=8)
        det = PD.detect_panels(np.zeros((300, 220, 3), np.uint8), path)
        assert det["boxes"] == [(0, 0, 300, 220)]
        assert str(PD.MIN_PANEL_SIDE_PX) in det["reason"]

    def test_a_full_resolution_stream_keeps_the_old_floor(self, tmp_path):
        """Nothing changes for a full-resolution embedded stream: at 5% of a
        2,000 px figure the fraction IS the old 100 px, so 60 px boxes are
        refused there exactly as they were before this change."""
        pytest.importorskip("onnxruntime")
        assert PD.min_panel_side(2000, 1500) == P._SEG_MIN_PANEL_SIDE == 100
        path = self._grid(tmp_path, 2000, 1500, 60, 60, rows=4, cols=4, gap=20)
        det = PD.detect_panels(np.zeros((2000, 1500, 3), np.uint8), path)
        assert det["boxes"] == [(0, 0, 2000, 1500)]
        assert "least 100 px" in det["reason"], det["reason"]


# ---------------------------------------------------------------------------
# the seam: segment_panel and _segment_one
# ---------------------------------------------------------------------------

def _parent(tmp_path, h=500, w=1000):
    gray = np.zeros((h, w), np.uint8)
    gray[50:450, 50:450] = 120
    gray[50:450, 550:950] = 60
    import fitz
    rgb = np.stack([gray] * 3, -1)
    pix = fitz.Pixmap(fitz.csRGB, w, h, rgb.tobytes(), False)
    png = tmp_path / "xref1.png"
    pix.save(str(png))
    panel = P.Panel(paper_id="p", panel_id="xref1", source="a.pdf",
                    acquisition=P.EMBEDDED_STREAM, width=w, height=h,
                    image_path=str(png))
    return panel, gray


class TestSeam:
    def test_segment_panel_carries_types_from_a_learned_seg(self, tmp_path):
        panel, gray = _parent(tmp_path)
        seg = {"boxes": [(50, 50, 450, 450), (50, 550, 450, 950)], "segmentation_uncertain": False,
               "reason": "split into 2", "segmenter": "learned",
               "classes": ["Blots", "Graphs"], "confidences": [0.9, 0.8]}
        recs = P.segment_panel(panel.as_dict(), gray, seg=seg)
        assert [r["panel_type"] for r in recs] == ["Blots", "Graphs"]
        assert [r["panel_type_confidence"] for r in recs] == [0.9, 0.8]
        assert all(r["segmenter"] == "learned" for r in recs)
        assert all("learned splitter" in r["warnings"][0] for r in recs)

    def test_gutter_crops_carry_no_type(self, tmp_path):
        panel, gray = _parent(tmp_path)
        recs = P.segment_panel(panel.as_dict(), gray)
        assert len(recs) == 2
        assert all(r["panel_type"] is None and r["segmenter"] == "gutter" for r in recs)

    def test_segment_one_learned_calls_the_detector_and_types_the_parent(self, tmp_path, monkeypatch):
        panel, gray = _parent(tmp_path)
        calls = []
        def fake(path, onnx=None, **kw):
            calls.append((path, onnx))
            return {"boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": False,
                    "reason": "one Blots panel covering 95% of the image; one panel",
                    "segmenter": "learned", "classes": ["Blots"], "confidences": [0.93],
                    "class_names": ["Blots", "Graphs"], "weights_sha256": "abc", "model_id": "m:abc",
                    "detections": [{"box": [0, 0, 500, 1000], "class": "Blots", "confidence": 0.93}]}
        monkeypatch.setattr(PD, "detect_panels_png", fake)
        warnings: list[str] = []
        recs = P._segment_one(panel, gray, "learned", "/m.onnx", warnings)
        assert recs == [] and warnings == []
        assert calls == [(panel.image_path, "/m.onnx")]
        assert panel.panel_type == "Blots" and panel.panel_type_confidence == 0.93
        assert panel.segmenter == "learned" and panel.detection["model_id"] == "m:abc"

    def test_segment_one_learned_types_a_small_panel_without_a_gray(self, tmp_path, monkeypatch):
        panel, _ = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": False, "reason": "one",
            "segmenter": "learned", "classes": ["Graphs"], "confidences": [0.8],
            "class_names": ["Graphs"], "weights_sha256": "x", "model_id": "m", "detections": []})
        assert P._segment_one(panel, None, "learned", None, []) == []
        assert panel.panel_type == "Graphs"

    def test_segment_one_gutter_leaves_the_parent_untouched(self, tmp_path):
        panel, gray = _parent(tmp_path)
        before = panel.as_dict()
        recs = P._segment_one(panel, gray, "gutter", None, [])
        assert len(recs) == 2 and panel.as_dict() == before

    def test_segment_one_uncertain_is_said_on_the_parent(self, tmp_path, monkeypatch):
        panel, gray = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": True,
            "reason": "99 sub-panels exceeds ...", "segmenter": "learned", "classes": [],
            "confidences": [], "class_names": ["A"], "weights_sha256": "x", "model_id": "m",
            "detections": []})
        warnings: list[str] = []
        assert P._segment_one(panel, gray, "learned", None, warnings) == []
        assert warnings and "coverage of this montage is unknown" in warnings[0]
        assert panel.panel_type is None

    def test_unsplit_figure_with_several_detections_gets_the_majority_class(self, tmp_path, monkeypatch):
        """A refused split used to leave the parent UNTYPED although the
        detector had seen its boxes -- and those whole chart figures were
        the ones the low-texture routing then let into the keypoint tier."""
        panel, gray = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": True,
            "reason": "kept sub-panels cover 5% ...", "segmenter": "learned",
            "classes": [], "confidences": [], "class_names": ["Blots", "Graphs"],
            "weights_sha256": "x", "model_id": "m",
            "detections": [{"box": [0, 0, 10, 10], "class": "Graphs", "confidence": 0.9},
                           {"box": [0, 0, 10, 10], "class": "Graphs", "confidence": 0.7},
                           {"box": [0, 0, 10, 10], "class": "Blots", "confidence": 0.95}]})
        warnings: list[str] = []
        # Below the montage gate (no gray): typed by majority, nothing cut.
        assert P._segment_one(panel, None, "learned", None, warnings) == []
        assert panel.panel_type == "Graphs"
        assert panel.panel_type_confidence == 0.8
        assert panel.detection["type_source"] == "majority_of_detections"
        assert "fallback" not in panel.detection

    def test_majority_class_ties_break_on_confidence_and_a_split_parent_stays_untyped(self, tmp_path, monkeypatch):
        assert P._majority_class([{"class": "Graphs", "confidence": 0.4},
                                  {"class": "Blots", "confidence": 0.9},
                                  {"class": None, "confidence": 1.0}]) == ("Blots", 0.9)
        assert P._majority_class([]) is None
        panel, gray = _parent(tmp_path)
        h, w = gray.shape
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, h, w // 2 - 20), (0, w // 2 + 20, h, w)],
            "segmentation_uncertain": False, "reason": "split into 2 sub-panels",
            "segmenter": "learned", "classes": ["Graphs", "Graphs"],
            "confidences": [0.9, 0.9], "class_names": ["Graphs"],
            "weights_sha256": "x", "model_id": "m",
            "detections": [{"box": [0, 0, h, w // 2 - 20], "class": "Graphs", "confidence": 0.9},
                           {"box": [0, w // 2 + 20, h, w], "class": "Graphs", "confidence": 0.9}]})
        recs = P._segment_one(panel, gray, "learned", None, [])
        assert len(recs) == 2 and all(r["panel_type"] == "Graphs" for r in recs)
        assert panel.panel_type is None          # the crops carry the type

    def _unsplit_with_boxes(self, uncertain, reason, n=3):
        dets = [{"box": [0, 0, 20, 20], "class": "Blots", "confidence": 0.9}
                for _ in range(n)]
        return lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": uncertain,
            "reason": reason, "segmenter": "learned", "classes": [], "confidences": [],
            "class_names": ["Blots"], "weights_sha256": "x", "model_id": "m",
            "detections": dets}

    def test_boxes_all_under_the_gate_fall_back_to_the_gutter_splitter(self, tmp_path, monkeypatch):
        """The s40478 class: a small render where the detector sees the
        panels but every box is under 100 px, so it returns one panel -- and
        a rendered figure that is not split is withheld by provenance. The
        gutters cut it instead, and the record says which splitter did."""
        panel, gray = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", self._unsplit_with_boxes(
            False, "34 detection(s), none at least 100 px on both sides; one panel"))
        warnings: list[str] = []
        recs = P._segment_one(panel, gray, "learned", None, warnings)
        assert len(recs) == 2
        assert all(r["segmenter"] == "gutter" and r["panel_type"] is None for r in recs)
        assert panel.panel_type == "Blots"           # majority of the detections
        assert panel.detection["fallback"]["segmenter"] == "gutter"
        assert panel.detection["fallback"]["outcome"] == "split into 2 sub-panels"
        assert "none at least 100 px" in panel.detection["fallback"]["why"]
        assert warnings == []                        # a split is not a coverage gap
        assert any("cut by the gutter splitter" in w for w in panel.warnings)

    def test_a_refused_learned_split_also_falls_back(self, tmp_path, monkeypatch):
        panel, gray = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", self._unsplit_with_boxes(
            True, "kept sub-panels cover 5% of the parent (< 10%) ...", n=4))
        recs = P._segment_one(panel, gray, "learned", None, [])
        assert len(recs) == 2 and panel.detection["fallback"]["segmenter"] == "gutter"

    def test_no_fallback_for_one_whole_panel_or_below_the_montage_gate(self, tmp_path, monkeypatch):
        panel, gray = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": False,
            "reason": "one Blots panel covering 95% of the image; one panel",
            "segmenter": "learned", "classes": ["Blots"], "confidences": [0.9],
            "class_names": ["Blots"], "weights_sha256": "x", "model_id": "m",
            "detections": [{"box": [0, 0, 500, 1000], "class": "Blots", "confidence": 0.9}]})
        assert P._segment_one(panel, gray, "learned", None, []) == []
        assert "fallback" not in panel.detection
        panel2, _ = _parent(tmp_path)
        monkeypatch.setattr(PD, "detect_panels_png", self._unsplit_with_boxes(
            False, "3 detection(s), none at least 100 px on both sides; one panel"))
        assert P._segment_one(panel2, None, "learned", None, []) == []   # no gray, no cut
        assert "fallback" not in panel2.detection

    def test_a_gutter_refusal_after_the_fallback_is_said_once(self, tmp_path, monkeypatch):
        panel, gray = _parent(tmp_path)
        gray = np.full_like(gray, 120)               # no gutters to find
        monkeypatch.setattr(PD, "detect_panels_png", self._unsplit_with_boxes(
            False, "3 detection(s), none at least 100 px on both sides; one panel"))
        warnings: list[str] = []
        assert P._segment_one(panel, gray, "learned", None, warnings) == []
        assert panel.detection["fallback"]["outcome"].startswith("refused")
        assert len(warnings) == 1 and "gutter fallback refused too" in warnings[0]

    def test_fallback_crops_are_typed_from_the_boxes_inside_them(self, tmp_path, monkeypatch):
        """Left crop (cols 50-450) holds two Graphs boxes: a chart. Right crop
        (cols 550-950) holds a Graphs box AND a Blots box: typed by the blot,
        because the blot can be the duplication. The gate can then see the
        chart crop and must leave the blot crop alone."""
        panel, gray = _parent(tmp_path)
        dets = [{"box": [60, 60, 120, 200], "class": "Graphs", "confidence": 0.9},
                {"box": [250, 60, 320, 200], "class": "Graphs", "confidence": 0.8},
                {"box": [60, 560, 120, 900], "class": "Graphs", "confidence": 0.95},
                {"box": [300, 560, 330, 900], "class": "Blots", "confidence": 0.7}]
        monkeypatch.setattr(PD, "detect_panels_png", lambda *a, **k: {
            "boxes": [(0, 0, 500, 1000)], "segmentation_uncertain": False,
            "reason": "4 detection(s), none at least 100 px on both sides; one panel",
            "segmenter": "learned", "classes": [], "confidences": [],
            "class_names": ["Blots", "Graphs"], "weights_sha256": "x", "model_id": "m",
            "detections": dets})
        recs = P._segment_one(panel, gray, "learned", None, [])
        assert len(recs) == 2
        by_col = sorted(recs, key=lambda r: r["crop_box"][1])
        assert by_col[0]["panel_type"] == "Graphs"
        assert by_col[0]["panel_type_confidence"] == 0.85
        assert by_col[1]["panel_type"] == "Blots"
        assert all(r["panel_type_source"] == "detections_inside_crop"
                   and r["segmenter"] == "gutter" for r in recs)

    def test_fallback_crop_with_no_box_inside_stays_untyped(self):
        recs = [{"crop_box": [0, 0, 100, 100]}, {"crop_box": [0, 200, 100, 300]}]
        P._type_fallback_crops(recs, [{"box": [10, 210, 50, 290], "class": "Blots",
                                       "confidence": 0.5}])
        assert "panel_type" not in recs[0]
        assert recs[1]["panel_type"] == "Blots"


# ---------------------------------------------------------------------------
# refusals: learned mode without a model never runs gutters
# ---------------------------------------------------------------------------

class TestRefusal:
    def test_extract_panels_learned_without_model_refuses(self, tmp_path, monkeypatch):
        pytest.importorskip("fitz")
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        res = P.extract_panels(tmp_path / "missing.pdf", out_dir=tmp_path / "o",
                               segment_montages=True, panel_detector="learned")
        assert res["success"] is False and res["panels_unavailable"] is True
        assert "learned panel detector" in res["error"] and "gutters" in res["error"]
        assert res["engine_status"]["learned_panel_detector_available"] is False

    def test_unknown_mode_refuses_rather_than_selecting_gutters(self, tmp_path):
        pytest.importorskip("fitz")
        res = P.extract_panels(tmp_path / "missing.pdf", out_dir=tmp_path / "o",
                               segment_montages=True, panel_detector="yolo")
        assert res["success"] is False and "not one of" in res["error"]

    def test_gutter_mode_does_not_probe_the_detector(self, tmp_path, monkeypatch):
        pytest.importorskip("fitz")
        called = []
        monkeypatch.setattr(PD, "panel_detector_status", lambda *a, **k: called.append(1) or {"available": False, "reason": "x", "install": "y", "weights_sha256": "", "weights_path": ""})
        assert P._learned_refusal(True, "gutter", None, "x") is None
        assert P._learned_refusal(False, "learned", None, "x") is None
        assert called == []

    def test_analyze_paper_images_learned_without_model_is_a_refusal_shape(self, tmp_path, monkeypatch):
        pytest.importorskip("fitz")
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        from metascience_observatory_image_analysis.image_forensics.image_analysis import analyze_paper_images
        import fitz
        doc = fitz.open(); doc.new_page(); pdf = tmp_path / "p.pdf"; doc.save(str(pdf)); doc.close()
        out = analyze_paper_images(str(pdf), out_dir=tmp_path / "o", segment_montages=True,
                                   panel_detector="learned")
        assert out["success"] is False and out.get("panels_unavailable") is True
        assert "n_duplicate_groups" not in out
        assert "learned panel detector" in out["error"]

    def test_gutter_default_result_says_segmentation_is_off(self, tmp_path):
        pytest.importorskip("fitz")
        from metascience_observatory_image_analysis.image_forensics.image_analysis import analyze_paper_images
        import fitz
        doc = fitz.open(); page = doc.new_page()
        rgb = (np.random.RandomState(0).rand(200, 200, 3) * 255).astype(np.uint8)
        pix = fitz.Pixmap(fitz.csRGB, 200, 200, rgb.tobytes(), False)
        page.insert_image(fitz.Rect(50, 50, 250, 250), pixmap=pix)
        pdf = tmp_path / "p.pdf"; doc.save(str(pdf)); doc.close()
        out = analyze_paper_images(str(pdf), out_dir=tmp_path / "o")
        assert out["panel_detector"] == {"mode": "off", "segmenter": None}


# ---------------------------------------------------------------------------
# stamp and sweep plumbing
# ---------------------------------------------------------------------------

class TestStamp:
    def test_stamp_requires_the_detector_flags(self):
        from metascience_observatory_image_analysis.image_forensics import retain
        assert "panel_detector" in retain.STAMP_FLAGS
        assert "panel_detector_weights_sha256" in retain.STAMP_FLAGS
        assert "panel_detector.py" in retain.FINGERPRINT_FILES
        with pytest.raises(ValueError):
            retain.make_stamp("s", {k: 0 for k in retain.STAMP_FLAGS if k != "panel_detector"})

    def test_sweep_id_distinguishes_the_splitter(self):
        from metascience_observatory_image_analysis.image_forensics import sweep
        a = sweep.default_sweep_id(True)
        b = sweep.default_sweep_id(True, "learned", "abcdef0123")
        assert a.endswith("_seg") and b.endswith("_seg-learned-abcdef")
        assert sweep.default_sweep_id(False).endswith("_noseg")

    def test_child_args_always_carry_the_resolved_detector(self):
        from metascience_observatory_image_analysis.image_forensics import sweep
        base = {"segment_montages": True, "include_supplements": False, "max_panels": 200,
                "emit_v2": True, "rendered_regions": False, "copy_move": False,
                "panel_detector": "gutter", "panel_detector_weights_sha256": "",
                 "reassemble_tiles": False, "keypoint_mode": "plain", "low_texture_keypoints": False, "hires_pixels": False, "adjacent_caption_labels": False, "stencil_art": False}
        stamp = {"sweep_id": "s"}
        # Since v1.52.0 the child's default is "auto", so the RESOLVED mode is
        # always passed -- a gutter sweep must say gutter.
        g = sweep._child_args(base, None, stamp, False)
        assert g[g.index("--panel-detector") + 1] == "gutter"
        learned = dict(base, panel_detector="learned", panel_detector_onnx="/m.onnx")
        args = sweep._child_args(learned, None, stamp, False)
        i = args.index("--panel-detector")
        assert args[i + 1] == "learned" and args[args.index("--panel-detector-onnx") + 1] == "/m.onnx"

    def test_run_sweep_learned_without_model_raises_before_spawning(self, tmp_path, monkeypatch):
        from metascience_observatory_image_analysis.image_forensics import sweep
        monkeypatch.delenv(PD.ENV_VAR, raising=False)
        (tmp_path / "paper").mkdir()
        with pytest.raises(RuntimeError, match="unavailable"):
            sweep.run_sweep(tmp_path, segment_montages=True, panel_detector="learned",
                            progress=False, log=lambda s: None)

    def test_child_refuses_a_model_that_differs_from_its_stamp(self, tmp_path, monkeypatch, capsys):
        pytest.importorskip("onnxruntime")
        from metascience_observatory_image_analysis.image_forensics import image_track
        path = _constant_model(tmp_path, _two_box_raw(), ["A", "B"])
        stamp = {"sweep_id": "s", "flags": {"panel_detector_weights_sha256": "0" * 64}}
        (tmp_path / "paper").mkdir()
        rc = image_track.main([str(tmp_path / "paper"), "--json", "--segment-montages",
                               "--panel-detector", "learned", "--panel-detector-onnx", str(path),
                               "--stamp-json", json.dumps(stamp)])
        assert rc == 3
        assert "differs from the sweep stamp" in capsys.readouterr().err


class TestLoadRgb:
    def test_an_undecodable_file_names_why(self, tmp_path):
        pytest.importorskip("fitz")
        bad = tmp_path / "bad.png"; bad.write_bytes(b"not a png")
        rgb, why = PD.load_rgb(bad)
        assert rgb is None and why
        det = PD.detect_panels_png(bad)
        assert det["segmentation_uncertain"] is True and why in det["reason"]

    def test_a_real_png_decodes_to_rgb(self, tmp_path):
        pytest.importorskip("fitz")
        import fitz
        pix = fitz.Pixmap(fitz.csRGB, 20, 10, bytes([1, 2, 3] * 200), False)
        png = tmp_path / "ok.png"; pix.save(str(png))
        rgb, why = PD.load_rgb(png)
        assert why == "" and rgb.shape == (10, 20, 3) and rgb[0, 0].tolist() == [1, 2, 3]


class TestLearnedSiblingsInThePhashTier:
    """MEASURED 2026-09-11: 47 of 53 pHash groups under the learned splitter were
    two tight crops of ONE parent. Under the recall-first policy those groups
    are kept and TAGGED `sibling_phash`; nothing is withheld."""

    def _pool(self, segmenter, same_parent=True):
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        a = IA._PoolPanel("u1", "a.pdf", {"panel_id": "x1-seg1", "acquisition": "crop_segment",
                                           "parent_panel_id": "x1", "segmenter": segmenter,
                                           "phash": "0000000000000000", "crop_box": [0, 0, 100, 100]})
        b = IA._PoolPanel("u2", "a.pdf", {"panel_id": "x1-seg2", "acquisition": "crop_segment",
                                           "parent_panel_id": "x1" if same_parent else "x2",
                                           "segmenter": segmenter,
                                           "phash": "0000000000000001", "crop_box": [0, 200, 100, 300]})
        return IA, a, b

    def test_learned_siblings_are_kept_and_tagged(self):
        IA, a, b = self._pool("learned")
        assert IA._learned_siblings(a, b) is True
        caveats: list[str] = []
        groups = IA._tier3_phash([a, b], caveats)
        assert len(groups) == 1 and groups[0]["sibling_phash"] is True
        assert "ONE parent" in groups[0]["sentence"]
        assert caveats and "sibling_phash" in caveats[0]

    def test_gutter_siblings_still_pair_by_phash(self):
        IA, a, b = self._pool("gutter")
        assert IA._learned_siblings(a, b) is False
        caveats: list[str] = []
        groups = IA._tier3_phash([a, b], caveats)
        assert len(groups) == 1 and groups[0]["sibling_phash"] is False and caveats == []

    def test_cross_parent_learned_crops_still_pair(self):
        IA, a, b = self._pool("learned", same_parent=False)
        assert IA._learned_siblings(a, b) is False
        g = IA._tier3_phash([a, b], [])
        assert len(g) == 1 and g[0]["sibling_phash"] is False

    def test_learned_mode_budget_is_larger_and_said(self):
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        assert IA._MAX_TRANSFORM_PAIRS_LEARNED > IA._MAX_TRANSFORM_PAIRS
