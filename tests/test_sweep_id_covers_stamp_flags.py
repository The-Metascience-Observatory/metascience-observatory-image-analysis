"""Every stamp flag that changes which panels exist, or how they are
compared, must change the sweep id.

`retain.STAMP_FLAGS` is the resume key: a paper is `is_done` only when its
stamp carries the sweep's flags. `default_sweep_id` decides which DIRECTORY a
sweep resumes in. When a flag is in the first and not the second, two
same-day sweeps differing only in that flag share a directory and refuse each
other's papers. `rendered_regions` was that flag on 2026-09-13: 617 papers
refused, and the sweep had to be relaunched with every flag spelled out.
"""
from metascience_observatory_image_analysis.image_forensics import retain as R
from metascience_observatory_image_analysis.image_forensics import sweep as S

# Flags that are legitimately absent from the id: they bound the work or
# choose an output format without changing which panels are compared.
_NOT_IN_ID = {"include_supplements", "max_panels", "emit_v2",
              "copy_move",  # opt-in tier 5; its groups are additive, the
                            # id already changes with the detector fingerprint
              "panel_detector_weights_sha256"}  # folded into `panel_detector`


def _id(**flags):
    base = dict(segment_montages=True, panel_detector="learned",
                weights_sha256="abcdef0123", reassemble_tiles=False,
                keypoint_mode="plain", low_texture_keypoints=False,
                rendered_regions=False)
    return S.default_sweep_id(**{**base, **flags})


def test_rendered_regions_changes_the_id():
    assert _id(rendered_regions=True) != _id(rendered_regions=False)
    assert _id(rendered_regions=True).endswith("_regions")


def test_every_panel_changing_stamp_flag_is_named_in_the_id():
    """A new STAMP_FLAGS entry must either move the id or be listed above
    with its reason -- never silently join the resume key alone."""
    considered = set(_NOT_IN_ID) | {
        "segment_montages", "panel_detector", "reassemble_tiles",
        "keypoint_mode", "low_texture_keypoints", "rendered_regions",
        "hires_pixels", "adjacent_caption_labels", "stencil_art", "clone_engine", "max_pairs",
        # Both ride on the model sha256 in the id (`_types-<sha6>`): `learned`
        # never runs without one.
        "panel_classifier", "panel_classifier_weights_sha256"}
    missing = [f for f in R.STAMP_FLAGS if f not in considered]
    assert not missing, f"decide whether these belong in the sweep id: {missing}"
    assert _id(segment_montages=False) != _id()
    assert _id(reassemble_tiles=True) != _id()
    assert _id(keypoint_mode="rootsift_g2nn") != _id()
    assert _id(low_texture_keypoints=True) != _id()
    # A verified larger rendition supplying the transformed tier's pixels is
    # a different answer (2026-09-14): the id says so.
    assert _id(hires_pixels=True) != _id()
    assert _id(hires_pixels=True).endswith("_hires")
    assert _id(adjacent_caption_labels=True) != _id()
    assert _id(adjacent_caption_labels=True).endswith("_adjlabels")
    assert _id(stencil_art=True) != _id()
    assert _id(stencil_art=True).endswith("_stencil")
    assert _id(panel_classifier_sha256="abcdef12").endswith("_types-abcdef")


def test_clone_engine_and_pair_budget_change_run_identity():
    assert _id(clone_engine="hybrid") != _id()
    assert _id(max_pairs=0) != _id()
    assert _id(max_pairs=0) != _id(max_pairs=400)


def test_recall_experiments_change_the_id_the_stamp_and_the_resume_key(monkeypatch, tmp_path):
    monkeypatch.delenv("METASCIENCE_IMAGE_EXPERIMENTS", raising=False)
    plain = _id()
    stamp_plain = R.make_stamp("s", {k: None for k in R.STAMP_FLAGS})
    assert stamp_plain["experiments"] == []
    monkeypatch.setenv("METASCIENCE_IMAGE_EXPERIMENTS", "spread_floor_px")
    assert _id() == plain + "_x-spread_floor_px"
    stamp_on = R.make_stamp("s", {k: None for k in R.STAMP_FLAGS})
    assert stamp_on["experiments"] == ["spread_floor_px"]
    from metascience_observatory_image_analysis.image_forensics import benchmark as B
    assert B.stamp_key(stamp_on) != B.stamp_key(stamp_plain)
