"""Tier-5 clone gate (`clone_gate`, experiments `clone_gate_v3` and
`clone_gate_v3_annotate`).

Every refusal rule is pinned against the false-positive class it exists for,
and the gate is pinned to KEEP a known positive (an exact paste on textured
content) -- a gate that refuses everything would pass the first half alone.
Measurement behind the thresholds: `docs/datasets/clone-gate-2026-10-24.md`.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from metascience_observatory_image_analysis.image_forensics import clone_gate as CG
from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
from metascience_observatory_image_analysis.image_forensics import panels as P


def _region(box):
    x0, y0, x1, y1 = box
    return {"bbox": list(box), "polygon": [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]],
            "area_px": (x1 - x0) * (y1 - y0)}


def _hit(a, b, *, affine=None, rotation=0.0, flip=False, scale=1.0, **extra):
    affine = affine if affine is not None else [[1.0, 0.0, b[0] - a[0]], [0.0, 1.0, b[1] - a[1]]]
    return {"found": True, "regions": [{"role": "A", **_region(a)}, {"role": "B", **_region(b)}],
            "affine": [list(map(float, r)) for r in affine], "rotation_deg": rotation, "flip": flip,
            "scale": scale, "n_inliers": 30, "review_annotations": [], "engine": "hybrid",
            "engines": ["keypoints"], "sentence": "a clone", **extra}


def _textured(shape=(300, 400), seed=0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(128, 40, shape).astype(np.float32), (0, 0), 1.5)
    return np.clip(g, 0, 255).astype(np.uint8)


BODY = {"refused_panel_types": frozenset({"Body Imaging"})}


def _judge(gray, hit, panel_type=None, params=None):
    maps = CG.PanelMaps(gray, cv2)
    f = CG.features(maps, hit)
    return [r for r, _ in CG.refusals(f, hit, panel_type, params=params)], f


A, B = (40, 30, 110, 90), (300, 200, 370, 260)


def _pasted():
    g = _textured()
    g[B[1]:B[3], B[0]:B[2]] = g[A[1]:A[3], A[0]:A[2]]
    return g


class TestKnownPositiveIsKept:
    def test_exact_paste_on_texture_stands(self):
        refused, f = _judge(_pasted(), _hit(A, B))
        assert refused == [], (refused, f)
        assert f["guniq_claim"] > .95 and f["guniq_margin"] > .3

    def test_a_near_translation_is_judged_at_the_copy_not_the_origin(self):
        """The matrix's translation column is the displacement at (0, 0). A
        0.5-degree rotation fitted far from the origin moves the claimed
        source by pixels; reading it from the column refused a real BioFors
        clone (IDD/424/040001) as not unique."""
        g = _textured((300, 900), 3)
        a, b = (40, 120, 110, 180), (760, 140, 830, 200)
        g[b[1]:b[3], b[0]:b[2]] = g[a[1]:a[3], a[0]:a[2]]
        theta = np.radians(.5)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        # A map that is a pure shift AT the regions' centres, 0.5 degrees off.
        ca, cb = np.array([75., 150.]), np.array([795., 170.])
        t = cb - rot @ ca
        affine = np.hstack([rot, t[:, None]])
        refused, f = _judge(g, _hit(a, b, affine=affine, rotation=.5))
        assert CG.is_translation(_hit(a, b, rotation=.5))
        assert "not_unique" not in refused, f


class TestEachFalsePositiveClassIsRefused:
    def test_gutter_line_matches_itself_along_its_length(self):
        rng = np.random.default_rng(1)
        w = np.full((300, 400), 250, np.float32)
        w[:, 200:203] = 30
        w = np.clip(w + rng.normal(0, 1.5, w.shape), 0, 255).astype(np.uint8)
        refused, _ = _judge(w, _hit((190, 20, 215, 120), (190, 140, 215, 240)))
        assert refused and refused[0] in {"untextured_region", "not_unique"}

    def test_neighbouring_identical_lanes_are_not_unique(self):
        rng = np.random.default_rng(2)
        lanes = np.full((200, 600), 230, np.float32)
        for k in range(8):
            cv2.ellipse(lanes, (50 + k * 70, 100), (22, 7), 0, 0, 360, 60, -1)
        lanes = np.clip(cv2.GaussianBlur(lanes, (0, 0), 2) + rng.normal(0, 2, lanes.shape), 0, 255)
        refused, _ = _judge(lanes.astype(np.uint8), _hit((25, 85, 75, 115), (95, 85, 145, 115)))
        assert "not_unique" in refused

    def test_a_region_shifted_onto_itself_is_self_overlap(self):
        refused, _ = _judge(_textured(), _hit((100, 100, 200, 160), (110, 100, 210, 160)))
        assert "self_overlap" in refused

    @staticmethod
    def _rim():
        rng = np.random.default_rng(3)
        d = np.full((300, 300), 240, np.float32)
        cv2.circle(d, (150, 150), 100, 90, 6)
        d = np.clip(cv2.GaussianBlur(d, (0, 0), 1) + rng.normal(0, 2, d.shape), 0, 255).astype(np.uint8)
        m = cv2.getRotationMatrix2D((150, 150), 40, 1.0)
        return d, _hit((40, 140, 80, 200), (60, 40, 120, 90), affine=m, rotation=40.0)

    def test_a_dish_rim_on_a_body_imaging_panel(self):
        d, hit = self._rim()
        assert _judge(d, hit, panel_type="Body Imaging", params=BODY)[0] == ["panel_type_not_clone_searched"]

    def test_KNOWN_GAP_a_rim_arc_rotated_onto_another_arc_of_an_untyped_panel(self):
        """KNOWN GAP, pinned so it flips deliberately. One arc of a ring
        rotated about the ring's centre onto another arc is a unique, textured
        match between separate regions; no rule refuses it on an UNTYPED
        panel. An isotropy floor for transformed hits would (the arc is 0.003
        isotropic) but cost 5 of 94 BioFors positives under the `hybrid`
        profile (2026-10-24). On the measured paper every dish and mouse sat
        on a Body Imaging panel; refusing that type is optional (off by
        default: the typer mislabels micrographs)."""
        d, hit = self._rim()
        refused, f = _judge(d, hit)
        assert refused == [] and f["isotropy"] < .01

    def test_a_refused_panel_type_when_asked_for(self):
        refused, _ = _judge(_pasted(), _hit(A, B), panel_type="Body Imaging", params=BODY)
        assert refused == ["panel_type_not_clone_searched"]

    def test_no_panel_type_is_refused_by_default(self):
        """The learned typer called fluorescence micrographs and a blot
        'Body Imaging' on a measured blot paper (2026-10-24)."""
        assert CG.REFUSED_PANEL_TYPES == frozenset()
        assert _judge(_pasted(), _hit(A, B), panel_type="Body Imaging")[0] == []

    def test_tiny_and_border_regions(self):
        g = _pasted()
        assert "tiny_region" in _judge(g, _hit((40, 30, 45, 35), (300, 200, 305, 205)))[0]
        assert "border_strip" in _judge(g, _hit((0, 0, 400, 4), (0, 290, 400, 294)))[0]

    def test_unrelated_regions_are_not_unique(self):
        """A pair the engine might verify by chance has no special claim."""
        refused, _ = _judge(_textured(), _hit(A, B))
        assert "not_unique" in refused


class TestFlatWindowsAreNotAlternatives:
    def test_a_constant_background_does_not_score_one(self):
        """OpenCV's normalised correlation is undefined on a constant window
        and reported +-1 there: a black background 'matched' a bench clone's
        core at 1.0 before flat windows were masked."""
        g = _textured((300, 400), 4)
        g[:, :150] = 0
        g[200:260, 300:370] = g[30:90, 200:270]
        _, f = _judge(g, _hit((200, 30, 270, 90), (300, 200, 370, 260)))
        assert f["guniq_second"] < .9 and f["core_second"] < .9, f


def _panel(uid, path, **fields):
    rec = {"panel_id": uid.split(":", 1)[-1], "source": "main.pdf",
           "acquisition": P.EMBEDDED_STREAM, "content_sha256": "", "placements": [],
           "phash": "0" * 16, "image_path": str(path)}
    rec.update(fields)
    return IA._PoolPanel(uid, "main.pdf", rec)


class TestWiring:
    @pytest.fixture
    def run(self, monkeypatch, tmp_path):
        from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        monkeypatch.setenv("METASCIENCE_TEXT_EXCLUSION", "off")
        path = tmp_path / "p.png"
        Image.fromarray(_pasted()).save(path)

        def fake(gray, **kw):
            hits = [_hit(A, B), _hit((100, 100, 200, 160), (110, 100, 210, 160))]
            return {"found": True, "searched": True, "complete": True, "reason": "",
                    "hits": hits, "coverage": {}}
        monkeypatch.setattr(copy_move_hybrid, "detect_copy_move_hybrid", fake)

        def go(experiments):
            monkeypatch.setenv("METASCIENCE_IMAGE_EXPERIMENTS", experiments)
            excluded, coverage = [], []
            groups = IA._tier5_hybrid([_panel("main.pdf:p1", path, width=400, height=300)],
                                      [], excluded, coverage, engine="hybrid_core")
            return groups, excluded, coverage
        return go

    def test_off_keeps_everything_and_measures_nothing(self, run):
        groups, excluded, coverage = run("")
        assert len(groups) == 2
        assert all("clone_gate" not in g["match_stats"] for g in groups)
        assert not [e for e in excluded if e.get("reason") == "clone_gate_refused"]

    def test_annotate_measures_and_keeps_everything(self, run):
        groups, excluded, _ = run("clone_gate_v3_annotate")
        assert len(groups) == 2
        verdicts = sorted(bool(g["match_stats"]["clone_gate"]["refused"]) for g in groups)
        assert verdicts == [False, True]
        assert not [e for e in excluded if e.get("reason") == "clone_gate_refused"]

    def test_gate_refuses_by_name_and_counts(self, run):
        groups, excluded, coverage = run("clone_gate_v3")
        assert len(groups) == 1 and groups[0]["match_stats"]["regions"][0]["bbox"] == list(A)
        refused = [e for e in excluded if e.get("reason") == "clone_gate_refused"]
        assert len(refused) == 1 and refused[0]["clone_gate"] == {"self_overlap": 1}
        assert coverage[0]["clone_gate"]["kept"] == 1


class TestReviewCap:
    def test_a_panel_keeps_its_best_ranked_hits_and_counts_the_rest(self, monkeypatch, tmp_path):
        from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        monkeypatch.setenv("METASCIENCE_TEXT_EXCLUSION", "off")
        monkeypatch.setenv("METASCIENCE_IMAGE_EXPERIMENTS", "clone_gate_v3")
        monkeypatch.setattr(CG, "MAX_PER_PANEL", 2)
        g = _textured((300, 600), 5)
        pairs = [((20 + 60 * k, 20, 70 + 60 * k, 70), (20 + 60 * k, 200, 70 + 60 * k, 250)) for k in range(4)]
        for a, b in pairs:
            g[b[1]:b[3], b[0]:b[2]] = g[a[1]:a[3], a[0]:a[2]]
        path = tmp_path / "p.png"
        Image.fromarray(g).save(path)
        monkeypatch.setattr(copy_move_hybrid, "detect_copy_move_hybrid",
                            lambda gray, **kw: {"found": True, "searched": True, "complete": True,
                                                "reason": "", "hits": [_hit(a, b) for a, b in pairs],
                                                "coverage": {}})
        excluded, coverage = [], []
        groups = IA._tier5_hybrid([_panel("main.pdf:p1", path, width=600, height=300)],
                                  [], excluded, coverage, engine="hybrid_core")
        assert len(groups) == 2
        refused = [e for e in excluded if e.get("reason") == "clone_gate_refused"]
        assert refused[0]["clone_gate"] == {"panel_review_cap": 2}


class TestCascadeDecidesLikeTheFullMeasurement:
    def test_same_verdicts(self):
        g = _pasted()
        hits = [_hit(A, B), _hit((100, 100, 200, 160), (110, 100, 210, 160)),
                _hit((40, 30, 45, 35), (300, 200, 305, 205)), _hit((10, 150, 70, 200), (200, 20, 260, 70))]
        full = [dict(h) for h in hits]
        cheap = [dict(h) for h in hits]
        CG.apply(g, full, full=True)
        CG.apply(g, cheap, full=False)
        assert [bool(h["clone_gate"]["refused"]) for h in full] == \
            [bool(h["clone_gate"]["refused"]) for h in cheap]
        assert any(h["clone_gate"]["features"].get("guniq_status") == "skipped_after_refusal" for h in cheap)

    def test_a_refused_panel_type_is_not_measured_at_all(self):
        hits = [_hit(A, B)]
        import unittest.mock as mock
        with mock.patch.object(CG, "REFUSED_PANEL_TYPES", frozenset({"Body Imaging"})), \
                mock.patch.dict(CG.DEFAULTS, {"refused_panel_types": frozenset({"Body Imaging"})}):
            CG.apply(_pasted(), hits, panel_type="Body Imaging")
        assert [r["reason"] for r in hits[0]["clone_gate"]["refused"]] == ["panel_type_not_clone_searched"]


class TestTranslationFirstForTheTemplateLattice:
    def test_a_rotated_reading_only_the_template_lattice_proposed_is_refused(self):
        g = _pasted()
        m = cv2.getRotationMatrix2D((75, 60), 30, 1.0)
        rotated = _hit(A, B, affine=m, rotation=30.0, engines=["dense_templates"])
        assert "transformed_proposal_only" in _judge(g, rotated)[0]
        corroborated = _hit(A, B, affine=m, rotation=30.0, engines=["dense_templates", "keypoints"])
        assert "transformed_proposal_only" not in _judge(g, corroborated)[0]

    def test_a_translation_from_the_template_lattice_is_judged_on_its_pixels(self):
        refused, _ = _judge(_pasted(), _hit(A, B, engines=["dense_templates"]))
        assert refused == []
