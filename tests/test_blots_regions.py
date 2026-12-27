"""blots/regions: which images are read, and where the blots are in them.

The census of a paper's images must add up -- every image record is either
scanned or counted by the run's reason for withholding it -- and the two
classification arms must merge by CONTAINMENT (a learned box is a whole
stack, a strip one row of it).
"""
from pathlib import Path

import pytest

from metascience_observatory_image_analysis.image_forensics.blots import regions as R
from metascience_observatory_image_analysis.image_forensics.blots.strips import Strip


def rec(pid, **kw):
    return {"uid": f"p.pdf:{pid}", "panel_id": pid, "doc": "p.pdf",
            "acquisition": kw.pop("acquisition", "embedded_stream"), "skip_reason": None, **kw}


@pytest.fixture
def paper(tmp_path):
    index = {"panels": [
        rec("xref1"),                                             # scanned
        rec("xref2", skip_reason="tiny"),                         # withheld by the run, scanned here
        rec("xref3", skip_reason="tile_member"),                  # ditto
        rec("xref4", skip_reason="page_furniture"),               # not scanned, counted
        rec("xref5", skip_reason="stencil"),                      # no file: counted by REASON
        rec("xref6", skip_reason="visible_crops_only"),           # stands down for its crop
        rec("xref6-visible1", acquisition="crop_segment", parent_panel_id="xref6"),
        rec("xref1-seg1", acquisition="crop_segment", parent_panel_id="xref1",
            crop_box=[0, 0, 10, 10]),                             # splitter crop WITH a file: a region
        rec("xref1-seg2", acquisition="crop_segment", parent_panel_id="xref1",
            crop_box=[0, 10, 10, 20]),                            # splitter crop, no file
        rec("xref7"),                                             # file missing on disk
        rec("tile1", acquisition="tile_composite", member_panel_ids=["xref8"]),
        rec("xref8", skip_reason="tile_member"),                  # represented by its composite
    ]}
    for pid in ("xref1", "xref2", "xref3", "xref4", "xref6", "xref6-visible1", "xref1-seg1",
                "tile1", "xref8"):
        (tmp_path / f"{pid}.png").write_bytes(b"")
    return index, tmp_path


def test_every_image_record_is_scanned_or_counted(paper):
    index, d = paper
    parents, not_scanned = R.select_parents(index, d)
    assert sorted(p.panel_id for p in parents) == ["tile1", "xref1", "xref2", "xref3", "xref6-visible1"]
    assert not_scanned == {"page_furniture": 1, "stencil": 1, "visible_crops_only": 1,
                           "no_image_file": 1, "tile_member_in_composite": 1}
    regions_only = {"xref1-seg1", "xref1-seg2"}
    assert len(parents) + sum(not_scanned.values()) + len(regions_only) == len(index["panels"])


SI = "p_supplementary_info_1.pdf"


def si_rec(pid, **kw):
    kw.setdefault("image_relpath", f"panels/si_p_supplementary_info_1/{pid}.png")
    return {**rec(pid, **kw), "uid": f"{SI}:{pid}", "doc": SI}


def test_supplement_images_are_read_from_their_own_folder(tmp_path):
    """10.1038--onc.2016.336: both PDFs hold an `xref37`. The supplement's
    record was scanned with the main figure's pixels, the main figure's visible
    crop was dropped, and every other supplement image was `no_image_file`."""
    d = tmp_path / "panels"
    si = d / "si_p_supplementary_info_1"
    si.mkdir(parents=True)
    index = {"panels": [
        rec("xref37", skip_reason="visible_crops_only", image_relpath="panels/xref37.png"),
        rec("xref37-visible1", acquisition="crop_segment", parent_panel_id="xref37",
            image_relpath="panels/xref37-visible1.png"),
        si_rec("xref8"), si_rec("xref37"),
        # No relpath: the workspace in image_path is gone, its tail still places the file.
        si_rec("xref9", image_relpath=None,
               image_path="/gone/panels/work/p/panels/si_p_supplementary_info_1/xref9.png"),
    ]}
    for f in (d / "xref37.png", d / "xref37-visible1.png",
              si / "xref8.png", si / "xref37.png", si / "xref9.png"):
        f.write_bytes(b"")
    parents, not_scanned = R.select_parents(index, d)
    assert {p.uid: p.png for p in parents} == {
        "p.pdf:xref37-visible1": d / "xref37-visible1.png",
        f"{SI}:xref8": si / "xref8.png",
        f"{SI}:xref37": si / "xref37.png",
        f"{SI}:xref9": si / "xref9.png"}
    assert not_scanned == {"visible_crops_only": 1}


def test_a_shared_panel_id_without_a_recorded_path_is_never_guessed(tmp_path):
    (tmp_path / "xref1.png").write_bytes(b"")
    index = {"panels": [rec("xref1", image_relpath="panels/xref1.png"),
                        si_rec("xref1", image_relpath=None)]}
    parents, not_scanned = R.select_parents(index, tmp_path)
    assert [p.uid for p in parents] == ["p.pdf:xref1"]
    assert not_scanned == {"no_image_file": 1}


def test_composite_members_and_run_crops_stay_in_their_document(tmp_path):
    for n in ("xref3.png", "tile1.png"):
        (tmp_path / n).write_bytes(b"")
    crop = dict(acquisition="crop_segment", parent_panel_id="xref3", crop_box=[0, 0, 9, 9],
                segmenter="learned", panel_type="Blots")
    index = {"panels": [
        rec("xref3", image_relpath="panels/xref3.png"),
        si_rec("tile1", acquisition="tile_composite", member_panel_ids=["xref3"],
               image_relpath="panels/tile1.png"),
        si_rec("xref3-seg1", image_relpath="", **crop)]}
    parents, _ = R.select_parents(index, tmp_path)
    assert {p.uid for p in parents} == {"p.pdf:xref3", f"{SI}:tile1"}
    main = next(p for p in parents if p.uid == "p.pdf:xref3")
    assert R.learned_blots(main, (99, 99), None, index).state == "not_run"


class FakeDetector:
    def __init__(self, seg):
        self.seg, self.calls = seg, []

    def __call__(self, png):
        self.calls.append(png)
        return self.seg


def parent():
    return R.Parent(rec("xref1"), Path("xref1.png"))


def test_learned_arm_keeps_blots_under_the_side_floor():
    seg = {"detections": [{"box": [10, 10, 30, 160], "class": "Blots", "confidence": 0.9},
                          {"box": [100, 0, 400, 400], "class": "Graphs", "confidence": 0.95},
                          {"box": [50, 10, 70, 160], "class": "Blots", "confidence": 0.6}]}
    arm = R.learned_blots(parent(), (800, 800), FakeDetector(seg), {"panels": []})
    assert (arm.state, arm.source) == ("ran", "detector")
    assert [b["box"] for b in arm.boxes] == [[10, 10, 30, 160], [50, 10, 70, 160]]
    assert arm.n_below_side_floor == 2          # 20 px rows under max(40, 5% of 800)


def test_learned_arm_states_are_named():
    down = R.learned_blots(parent(), (100, 100), FakeDetector({"unavailable": True, "reason": "x"}),
                           {"panels": []})
    assert down.state == "refused" and down.refusal.code == "detector_unavailable"
    none = R.learned_blots(parent(), (100, 100), None, {"panels": []})
    assert none.state == "not_run" and none.refusal.code == "typer_not_run"
    crops = {"panels": [rec("xref1-seg1", acquisition="crop_segment", parent_panel_id="xref1",
                            crop_box=[0, 0, 50, 90], segmenter="learned", panel_type="Blots"),
                        rec("xref1-seg2", acquisition="crop_segment", parent_panel_id="xref1",
                            crop_box=[50, 0, 99, 90], segmenter="learned", panel_type="Graphs")]}
    run = R.learned_blots(parent(), (100, 100), None, crops)
    assert (run.state, run.source) == ("ran", "run_crops") and [b["box"] for b in run.boxes] == [[0, 0, 50, 90]]
    typed_nothing = {"panels": [crops["panels"][1]]}
    looked = R.learned_blots(parent(), (100, 100), None, typed_nothing)
    assert looked.state == "ran" and looked.boxes == []      # looked, saw no blot: not "not_run"


def strip(box):
    return Strip(box=box, band_h=6.0, band_w=30.0, n_blobs=4, softness=0.5)


def test_regions_merge_by_containment_not_iou():
    stack = [0, 0, 120, 300]
    arm = R.LearnedArm("ran", [{"box": stack}, {"box": [400, 400, 450, 600]}], "detector")
    rows = [strip((10, 20, 30, 280)), strip((40, 20, 60, 280)), strip((200, 20, 220, 280))]
    assert R._inter(rows[0].box, stack) / (R._area(rows[0].box) + R._area(stack)) < 0.2   # IoU would miss
    regions = R.merge_regions("u", rows, arm)
    assert [r.basis for r in regions] == ["both", "both", "band_rows", "learned"]
    assert regions[0].learned_box == 0 and regions[3].learned_box == 1
    assert regions[3].refusal.code == "no_band_rows_found" and regions[3].strip is None


def test_pair_exclusions():
    a = R.Parent(rec("x1", content_sha256="s1"), Path("x1.png"))
    b = R.Parent(rec("x2", content_sha256="s1"), Path("x2.png"))
    c = R.Parent(rec("x3", content_sha256="s3"), Path("x3.png"))
    r1 = R.Region(a.uid, (0, 0, 10, 100), "band_rows")
    r2 = R.Region(a.uid, (5, 50, 15, 150), "band_rows")
    r3 = R.Region(a.uid, (40, 0, 50, 100), "band_rows")
    assert R.pair_exclusion(a, r1, a, r2) == "same_pixels"
    assert R.pair_exclusion(a, r1, a, r3) is None
    assert R.pair_exclusion(a, r1, b, R.Region(b.uid, r1.box, "band_rows")) == "same_pixels"
    assert R.pair_exclusion(a, r1, c, R.Region(c.uid, r1.box, "band_rows")) is None
    pmc = R.Parent(rec("f2", doc_role="pmc_render", placements=[{"figure_label": "Fig. 2"}]), Path("a"))
    pub = R.Parent(rec("g2", doc_role="publisher_render", placements=[{"figure_label": "Figure 2"}]), Path("b"))
    pub3 = R.Parent(rec("g3", doc_role="publisher_render", placements=[{"figure_label": "Figure 3"}]), Path("c"))
    reg = R.Region("x", (0, 0, 10, 10), "band_rows")
    assert R.pair_exclusion(pmc, reg, pub, reg) == "alternate_rendition"
    assert R.pair_exclusion(pmc, reg, pub3, reg) is None
