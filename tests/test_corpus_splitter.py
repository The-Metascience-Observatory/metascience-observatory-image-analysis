"""The corpus lane's tile splitter: what is kept from the model's raw boxes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics import corpus_splitter as cs


def raw(rows):
    """(labels, boxes, scores) from (label, x0, y0, x1, y1, score) rows."""
    return (np.array([r[0] for r in rows]), np.array([r[1:5] for r in rows], np.float32),
            np.array([r[5] for r in rows], np.float32))


def detector(rows):
    return cs.Detector("unused.engine", infer=lambda images, sizes: raw(rows))


def test_boxes_come_back_as_rows_and_columns_with_their_class():
    result = detector([(2, 10, 20, 110, 220, 0.9), (0, 300, 40, 600, 70, 0.8)])(np.zeros((400, 640, 3), np.uint8))
    assert result["boxes"] == [(20, 10, 220, 110), (40, 300, 70, 600)]
    assert result["classes"] == ["Microscopy", "Blots"]
    assert result["confidences"] == [0.9, 0.8]
    assert result["class_names"] == list(cs.CLASS_NAMES) and not result["segmentation_uncertain"]


def test_low_scores_duplicates_and_slivers_are_dropped():
    result = detector([
        (2, 10, 10, 210, 210, 0.9),
        (3, 12, 12, 212, 212, 0.8),          # the same tile again, another class
        (2, 300, 10, 500, 210, 0.49),        # under the floor
        (0, 300, 300, 600, 320, 0.7),        # 20 px tall: under the side floor
    ])(np.zeros((400, 640, 3), np.uint8))
    assert result["boxes"] == [(10, 10, 210, 210)] and result["classes"] == ["Microscopy"]
    assert result["boxes_too_small"] == 1


def test_nothing_kept_is_one_untyped_whole_figure():
    result = detector([(1, 0, 0, 50, 50, 0.2)])(np.zeros((300, 500, 3), np.uint8))
    assert result["boxes"] == [(0, 0, 300, 500)] and result["classes"] == [] and result["confidences"] == []


def test_boxes_are_clipped_to_the_figure():
    result = detector([(2, -5.4, -3, 700, 420, 0.9)])(np.zeros((400, 640, 3), np.uint8))
    assert result["boxes"] == [(0, 0, 400, 640)]


def test_the_model_sees_a_plain_resize_in_unit_range():
    seen = {}

    def infer(images, sizes):
        seen["images"], seen["sizes"] = images, sizes
        return raw([(2, 0, 0, 100, 100, 0.9)])
    cs.Detector("unused.engine", infer=infer, input_size=(96, 64))(np.full((200, 300, 3), 255, np.uint8))
    assert seen["images"].shape == (1, 3, 96, 64) and seen["images"].dtype == np.float32
    assert float(seen["images"].max()) == 1.0 and seen["sizes"].tolist() == [[300, 200]]


def test_selection_matches_the_rule_chosen_on_validation():
    """`select` is `scripts/panel_split/postprocess.clean` at the floor and rule scored there."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "panel_split"))
    postprocess = pytest.importorskip("postprocess")
    rng = np.random.default_rng(0)
    for _ in range(20):
        xy = rng.uniform(0, 800, (60, 2))
        boxes = np.concatenate([xy, xy + rng.uniform(40, 300, (60, 2))], 1)
        boxes[30:] = boxes[:30] + rng.uniform(-8, 8, (30, 4))        # near-duplicates
        scores = rng.uniform(0.2, 1.0, 60)
        want = postprocess.clean(boxes.tolist(), scores.tolist(), cs.SCORE_FLOOR, f"iou{cs.DUPLICATE_IOU}")
        got = cs.select(np.zeros(60, int), boxes, scores, 2000, 2000, min_side=0)[2]
        assert got == [round(float(scores[i]), 4) for i in want]


def test_a_missing_engine_is_named_not_read_as_no_panels(tmp_path):
    with pytest.raises(cs.SplitterUnavailable):
        cs.Detector(tmp_path / "absent.engine")
