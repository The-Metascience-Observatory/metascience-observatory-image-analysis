"""The channel/overlay measurement, on synthetic panels with a known answer.

A grey field and the two-channel merge built FROM it must measure as a
re-show with a high rank correlation on the shared channel; a grey field
against a merge built from a DIFFERENT field must not; two grey panels, two
merges, and a grey micrograph embedded in a colourful figure must abstain
by name. Every detector needs a known positive (LESSONS.md section 4).
"""
from __future__ import annotations

import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics import channel_overlay as CO

pytest.importorskip("cv2")


def _field(seed: int, shape=(180, 240)) -> np.ndarray:
    """A puncta-like grey micrograph: dark background, bright blobs."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.float32)
    for _ in range(60):
        y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 6)), float(rng.uniform(120, 255)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + rng.normal(0, 4, shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _grey_bgr(g: np.ndarray) -> np.ndarray:
    return np.dstack([g, g, g])


def _merge(green: np.ndarray, red: np.ndarray, *, stretch: float = 1.0) -> np.ndarray:
    """A two-channel merge (BGR): the green channel carries `green`, the red
    channel `red`; `stretch` re-scales the green as a contrast change would."""
    g = np.clip(green.astype(float) * stretch, 0, 255).astype(np.uint8)
    return np.dstack([np.zeros_like(g), g, red])


IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


class TestTheKnownPositive:
    def test_a_grey_channel_inside_its_own_merge_measures_high(self):
        a = _field(1)
        blk = CO.measure(_grey_bgr(a), _merge(a, _field(2)), IDENTITY)
        assert blk["status"] == "measured"
        assert blk["roles"] == "grey_vs_colour" and blk["single_side"] == "A"
        assert blk["best_channel"] == "green" and blk["r_channel"] > 0.9
        assert blk["active_b"] == ["green", "red"]

    def test_the_rank_correlation_survives_a_contrast_stretch(self):
        """A merge is re-encoded and stretched; Spearman is blind to a
        monotone remap where Pearson is not."""
        a = _field(3)
        blk = CO.measure(_grey_bgr(a), _merge(a, _field(4), stretch=0.55), IDENTITY)
        assert blk["status"] == "measured" and blk["r_channel"] > 0.9

    def test_the_single_channel_may_be_on_either_side(self):
        a = _field(5)
        blk = CO.measure(_merge(a, _field(6)), _grey_bgr(a), IDENTITY)
        assert blk["single_side"] == "B" and blk["best_channel"] == "green"

    def test_a_green_only_panel_inside_a_green_plus_red_merge(self):
        """The pseudo-colour variant (`10.7554--elife.62155`): the single
        channel is itself coloured, and the merge adds a second."""
        a = _field(7)
        single = _merge(a, np.zeros_like(a))        # green only
        blk = CO.measure(single, _merge(a, _field(8)), IDENTITY)
        assert blk["status"] == "measured"
        assert blk["roles"] == "single_vs_multi" and blk["single_channel"] == "green"
        assert blk["best_channel"] == "green" and blk["r_channel"] > 0.9

    def test_the_correlation_is_taken_inside_the_box_when_given(self):
        a = _field(9)
        other = _field(10)
        # Only the left half of the merge carries `a`; the right half is
        # another field. Over the whole overlap the agreement is diluted;
        # inside the box it is not.
        composite = a.copy()
        composite[:, 120:] = other[:, 120:]
        merged = _merge(composite, _field(11))
        whole = CO.measure(_grey_bgr(a), merged, IDENTITY)
        boxed = CO.measure(_grey_bgr(a), merged, IDENTITY, box_b=[0, 0, 120, 180])
        assert boxed["region"] == "inlier_box" and whole["region"] == "overlap"
        assert boxed["r_channel"] > whole["r_channel"]
        assert boxed["r_channel"] > 0.9


class TestWhatMustNotClear:
    def test_a_recoloured_different_field_is_low(self):
        """The real class this module must not clear: a grey image and a
        merge of SOMETHING ELSE. Roles say asymmetry; the correlation says
        the channel is not in there."""
        blk = CO.measure(_grey_bgr(_field(12)), _merge(_field(13), _field(14)), IDENTITY)
        assert blk["status"] == "measured"
        assert blk["r_channel"] < 0.3

    def test_two_grey_panels_abstain(self):
        blk = CO.measure(_grey_bgr(_field(15)), _grey_bgr(_field(15)), IDENTITY)
        assert blk["status"] == "abstained" and "no channel asymmetry" in blk["reason"]

    def test_two_merges_abstain(self):
        a, b = _field(16), _field(17)
        blk = CO.measure(_merge(a, b), _merge(a, b), IDENTITY)
        assert blk["status"] == "abstained" and "no channel asymmetry" in blk["reason"]

    def test_a_grey_image_inside_a_colourful_figure_abstains_by_name(self):
        """`10.1128--jvi.00651-17` Fig 10C vs Fig 7: the whole figure is
        colourful, the matched region is the grey micrograph itself. That
        is a grey image shown twice -- exactly what this module must NOT
        read as a channel in its merge."""
        a = _field(18)
        figure = np.zeros((180, 480, 3), np.uint8)
        figure[:, :240] = _grey_bgr(a)                       # the grey panel
        figure[:, 240:] = _merge(_field(19), _field(20))     # colour elsewhere
        blk = CO.measure(_grey_bgr(a), figure, IDENTITY, box_b=[0, 0, 240, 180])
        assert blk["status"] == "abstained"
        assert "matched region of the colour panel is itself grey" in blk["reason"]

    def test_missing_pixels_abstain_and_say_which(self):
        blk = CO.measure(None, _merge(_field(21), _field(22)), IDENTITY)
        assert blk["status"] == "abstained" and "one panel" in blk["reason"]
        assert CO.measure(None, None)["reason"].endswith("both panels")

    def test_a_flat_single_channel_abstains(self):
        flat = np.full((180, 240), 40, np.uint8)
        blk = CO.measure(_grey_bgr(flat), _merge(_field(23), _field(24)), IDENTITY)
        assert blk["status"] == "abstained" and "flat" in blk["reason"]


class TestTheSentence:
    def test_describe_names_sides_channel_and_region(self):
        a = _field(25)
        blk = CO.measure(_grey_bgr(a), _merge(a, _field(26)), IDENTITY)
        text = CO.describe(blk)
        assert text.startswith("Panel A is a grey single channel and panel B a merge of 2 channels")
        assert "green channel reproduces the single channel at rank r = " in text
        assert blk["r_channel"] > 0.9
        assert text.endswith("aligned overlap.")

    def test_describe_is_empty_for_an_abstained_block(self):
        assert CO.describe(CO.measure(None, None)) == ""
        assert CO.describe(None) == ""


class TestActiveChannelsUnderColourBleed:
    """A DAPI-only panel is blue in every pixel's ordering but not blue in
    every pixel's VALUE: JPEG and colour casts leave red and green at ~35% of
    blue, and the white scale bar and letter are bright in all three. Scored
    by raw level over chromatic pixels, that panel reads [blue, green, red]
    and the overlay demotion abstains for "no channel asymmetry" -- measured
    2026-09-14 on `10.1242/dev.134627` Figure 6, five DAPI-vs-merge pairs
    filed as duplication evidence. Scored by each channel's EXCESS over the
    pixel's minimum, the same panels read [blue] against [blue, green].
    """

    @staticmethod
    def _dapi(field: np.ndarray, bleed: float = 0.35) -> np.ndarray:
        cast = np.clip(field.astype(float) * bleed, 0, 255).astype(np.uint8)
        bgr = np.dstack([field, cast, cast])
        bgr[6:14, 200:236] = 255          # the white scale bar
        return bgr

    @staticmethod
    def _dapi_merge(field: np.ndarray, green: np.ndarray, bleed: float = 0.35) -> np.ndarray:
        cast = np.clip(field.astype(float) * bleed, 0, 255).astype(np.uint8)
        bgr = np.dstack([field, np.maximum(cast, green), cast])
        bgr[6:14, 200:236] = 255
        return bgr

    def test_a_dapi_panel_with_colour_bleed_is_blue_only(self):
        a = _field(11)
        assert [CO._NAMES[i] for i in CO.active_channels(self._dapi(a))] == ["blue"]
        assert [CO._NAMES[i] for i in CO.active_channels(self._dapi_merge(a, _field(12)))] == ["blue", "green"]

    def test_a_dapi_panel_beside_its_own_merge_is_measured_not_abstained(self):
        a = _field(13)
        blk = CO.measure(self._dapi(a), self._dapi_merge(a, _field(14)), IDENTITY)
        assert blk["status"] == "measured", blk.get("reason")
        assert blk["roles"] == "single_vs_multi" and blk["single_channel"] == "blue"
        assert blk["best_channel"] == "blue" and blk["r_channel"] > 0.9


def _bgr(blue=None, green=None, red=None, shape=(180, 240)) -> np.ndarray:
    z = np.zeros(shape, np.uint8)
    return np.dstack([blue if blue is not None else z,
                      green if green is not None else z,
                      red if red is not None else z])


class TestChannelReshow:
    """`measure_reshow`: the same field with a channel added or removed,
    judged channel by channel inside the region. The positives are the
    shapes of Dan's 2026-09-29 `false_positive_overlay` labels that
    `measure` abstained on; the negatives are the shapes that must stay
    evidence -- above all a shared channel that does NOT reproduce, the
    reused-field signature of true issue jbc.m115.678185 IMGDUP-47."""

    def test_green_only_beside_green_plus_red(self):
        g = _field(11)
        blk = CO.measure_reshow(_bgr(green=g), _bgr(green=g, red=_field(12)), IDENTITY)
        assert blk["status"] == "measured" and blk["reshow"] is True
        assert blk["shared"] == ["green"] and blk["exclusive_b"] == ["red"]

    def test_dapi_plus_green_beside_the_triple_merge(self):
        """Two channels vs three: `measure` abstains here ("no channel
        asymmetry"), the class 10 of the 43 abstentions had."""
        d, g = _field(13), _field(14)
        a, b = _bgr(blue=d, green=g), _bgr(blue=d, green=g, red=_field(15))
        assert CO.measure(a, b, IDENTITY)["status"] == "abstained"
        blk = CO.measure_reshow(a, b, IDENTITY)
        assert blk["reshow"] is True and sorted(blk["shared"]) == ["blue", "green"]

    def test_dapi_plus_green_beside_dapi_plus_red(self):
        d = _field(16)
        blk = CO.measure_reshow(_bgr(blue=d, green=_field(17)), _bgr(blue=d, red=_field(18)), IDENTITY)
        assert blk["reshow"] is True
        assert blk["shared"] == ["blue"] and blk["exclusive_a"] == ["green"]
        assert blk["exclusive_b"] == ["red"]

    def test_a_reused_dapi_field_under_a_different_green_is_not_a_reshow(self):
        """Green in BOTH panels, uncorrelated: the manipulation signature."""
        d = _field(19)
        blk = CO.measure_reshow(_bgr(blue=d, green=_field(20)), _bgr(blue=d, green=_field(21)), IDENTITY)
        assert blk["status"] == "measured" and blk["reshow"] is False
        assert "do not reproduce" in blk["reason"]

    def test_the_same_merge_twice_is_not_a_reshow(self):
        d, g = _field(22), _field(23)
        blk = CO.measure_reshow(_bgr(blue=d, green=g), _bgr(blue=d, green=g), IDENTITY)
        assert blk["reshow"] is False and "one side only" in blk["reason"]

    def test_green_only_beside_red_only_is_not_decided_here(self):
        """No shared channel: co-localisation and a recoloured copy look alike."""
        g = _field(24)
        blk = CO.measure_reshow(_bgr(green=g), _bgr(red=g), IDENTITY)
        assert blk["reshow"] is False and "no channel present on both" in blk["reason"]

    def test_a_grey_pair_abstains(self):
        g = _field(25)
        blk = CO.measure_reshow(_grey_bgr(g), _grey_bgr(g), IDENTITY)
        assert blk["status"] == "abstained" and "grey" in blk["reason"]

    def test_a_partial_marker_does_not_count_as_absent(self):
        """The safety knob: a marker at half strength is PRESENT, so the
        reused-DAPI shape cannot clear on the DAPI alone."""
        d = _field(26)
        half = (_field(27).astype(float) * 0.5).astype(np.uint8)
        blk = CO.measure_reshow(_bgr(blue=d, green=_field(28)), _bgr(blue=d, green=half), IDENTITY)
        assert blk["reshow"] is False


    def test_one_brightfield_field_with_different_overlays_is_not_a_reshow(self):
        """A GREY backdrop carries the same structure in every raw channel,
        so raw channels 'reproduce' whatever colour sits on top (measured on
        pnas.2411492122 IMGDUP-15: shared red r=0.93 from the brightfield
        alone). There the chromatic excess is compared, and a red overlay
        against a different green-and-red overlay does not reproduce."""
        grey = (_field(40).astype(float) * 0.4 + 90).astype(np.uint8)
        over_a, over_b = _field(41), _field(42)
        a = np.dstack([grey, grey, np.clip(grey.astype(int) + over_a // 2, 0, 255).astype(np.uint8)])
        b = np.dstack([grey,
                       np.clip(grey.astype(int) + over_b // 2, 0, 255).astype(np.uint8),
                       np.clip(grey.astype(int) + over_b // 2, 0, 255).astype(np.uint8)])
        blk = CO.measure_reshow(a, b, IDENTITY)
        assert blk["correlated"] == "chromatic_excess" and blk["floor_a"] > CO.RESHOW_DARK_FLOOR
        assert blk["reshow"] is False

    def test_dark_field_fluorescence_correlates_channel_levels(self):
        g = _field(43)
        blk = CO.measure_reshow(_bgr(green=g), _bgr(green=g, red=_field(44)), IDENTITY)
        assert blk["correlated"] == "channel_level" and blk["reshow"] is True


#: An unmoved, unmirrored fit: what a channel beside its own merge records.
_UPRIGHT = {"flip": False, "rotation_deg": 0.0, "scale": 1.0}


class TestReshowDecisionNeedsRegistration:
    def test_a_shifted_field_is_never_a_reshow(self):
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        blk = {"status": "measured", "reshow": True}
        assert IA._is_channel_reshow({"channel_reshow": blk, "same_registration": True, **_UPRIGHT})
        assert IA._is_channel_reshow({"channel_reshow": blk, "translation_frac": 0.02, **_UPRIGHT})
        assert not IA._is_channel_reshow({"channel_reshow": blk, "translation_frac": 0.44,
                                          "same_registration": False, **_UPRIGHT})
        assert not IA._is_channel_reshow({"channel_reshow": {**blk, "reshow": False},
                                          "same_registration": True, **_UPRIGHT})
        assert not IA._is_channel_reshow({"channel_reshow": {"status": "abstained"},
                                          "same_registration": True, **_UPRIGHT})

    def test_a_mirrored_rotated_or_rescaled_copy_is_never_a_reshow(self):
        # A flip match is fitted against the MIRRORED target, so b = fliplr(a)
        # recovers the identity and `same_registration` reads True. Orientation
        # must be checked on its own (review 2026-10-01).
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        reshow = {"channel_reshow": {"status": "measured", "reshow": True},
                  "same_registration": True, "translation_frac": 0.0}
        overlay = {"channel_overlay": {"status": "measured", "r_channel": 0.95},
                   "same_registration": True, "translation_frac": 0.0}
        for stats in (reshow, overlay):
            rule = IA._is_channel_reshow if stats is reshow else IA._is_channel_overlay
            assert rule({**stats, **_UPRIGHT})
            assert not rule({**stats, **_UPRIGHT, "flip": True})
            assert not rule({**stats, **_UPRIGHT, "rotation_deg": 90.0})
            assert not rule({**stats, **_UPRIGHT, "scale": 1.25})
            # Unmeasured orientation is not identity.
            assert not rule(stats)
            # The measurement alone, for callers that ask only that.
            assert rule(stats, registered=True)

    def test_the_single_channel_rule_needs_the_same_framing_too(self):
        # 7 of 9 reviewed Masliah true issues are SHIFTED fields
        # (translation_frac 0.44-1.5): a single channel moved inside a merge
        # is a reused field, not the figure's layout.
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        stats = {"channel_overlay": {"status": "measured", "r_channel": 0.95},
                 "same_registration": False, "translation_frac": 0.44, **_UPRIGHT}
        assert not IA._is_channel_overlay(stats)
        assert IA._is_channel_overlay({**stats, "translation_frac": 0.01})


def _dots(seed: int, n: int = 6, shape=(180, 240)) -> np.ndarray:
    """A SPARSE channel: a few bright puncta on black."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.uint8)
    for _ in range(n):
        y, x = rng.integers(10, shape[0] - 10), rng.integers(10, shape[1] - 10)
        cv2.circle(img, (int(x), int(y)), 3, 220, -1)
    return img


def _add(*layers) -> np.ndarray:
    return np.clip(sum(l.astype(float) for l in layers), 0, 255).astype(np.uint8)


class TestColourUnmix:
    """`measure_unmix`: one hue (or colour plane) beside a panel that adds
    colour to it, by linear unmix. The positives are the shapes that made
    `measure` and `measure_reshow` miss 302 of Dan's labelled overlay false
    positives (frozen set, 2026-10-24); the negatives are the shapes that must
    stay evidence."""

    def test_a_yellow_green_pseudocolour_beside_its_merge(self):
        """A non-primary hue: `measure` sees two active channels, not one."""
        g = _field(50)
        single = _bgr(green=g, red=(g * 0.6).astype(np.uint8))
        merge = _bgr(blue=_field(51), green=g, red=(g * 0.6).astype(np.uint8))
        blk = CO.measure_unmix(single, merge, IDENTITY)
        assert blk["status"] == "measured" and blk["unmix"] is True
        assert blk["single_side"] == "A" and blk["paths"][-1]["k"] == 1

    def test_a_sparse_extra_channel_counts(self):
        """A few red puncta beside a dense green field: under
        `measure_reshow`'s mean-share bar, counted here by pixels."""
        g = _add(_field(52), _field(152), _field(252))
        a, b = _bgr(green=g), _bgr(green=g, red=_dots(53))
        assert CO.measure_reshow(a, b, IDENTITY)["reshow"] is False
        blk = CO.measure_unmix(a, b, IDENTITY)
        assert blk["unmix"] is True and blk["paths"][-1]["n_off_merge"] >= CO.UNMIX_MERGE_MIN_PIXELS

    def test_a_grey_channel_drawn_white_in_the_merge(self):
        g = _field(54)
        merge = _add(_grey_bgr(g), _bgr(blue=_field(55)), _bgr(red=_field(56)))
        blk = CO.measure_unmix(_grey_bgr(g), merge, IDENTITY)
        assert blk["unmix"] is True

    def test_a_marker_leaking_into_the_merges_green(self):
        """The merge's green also carries an orange marker's green."""
        g, o = _field(57), _field(58)
        merge = _bgr(blue=_field(59), green=_add(g, (o * 0.6).astype(np.uint8)), red=o)
        blk = CO.measure_unmix(_bgr(green=g), merge, IDENTITY)
        assert blk["unmix"] is True

    def test_two_colours_beside_three(self):
        d, g = _field(60), _field(61)
        blk = CO.measure_unmix(_bgr(blue=d, green=g), _bgr(blue=d, green=g, red=_dots(62, n=20)), IDENTITY)
        assert blk["unmix"] is True and blk["paths"][-1]["k"] == 2

    def test_the_same_merge_twice_is_not_an_unmix(self):
        d, g = _field(63), _field(64)
        m = _bgr(blue=d, green=g, red=_dots(65))
        blk = CO.measure_unmix(m, m.copy(), IDENTITY)
        assert blk["status"] == "measured" and blk["unmix"] is False

    def test_a_reused_dapi_field_under_another_marker_is_not_an_unmix(self):
        """DAPI reproduces, the green marker does not: every channel the
        single side carries must be reproduced."""
        d = _field(66)
        for other in (_bgr(blue=d, red=_field(67)), _bgr(blue=d, green=_field(68))):
            blk = CO.measure_unmix(_bgr(blue=d, green=_field(69)), other, IDENTITY)
            assert blk["unmix"] is False, blk["reason"]

    def test_a_different_field_recoloured_is_not_an_unmix(self):
        blk = CO.measure_unmix(_bgr(green=_field(70)), _bgr(green=_field(71), red=_field(72)), IDENTITY)
        assert blk["unmix"] is False

    def test_a_grey_photograph_with_painted_colour_abstains(self):
        """Region outlines on one grey section, a dish with and without
        stained colonies: not a channel overlay, so not decided here."""
        grey = (_field(73).astype(float) * 0.4 + 120).astype(np.uint8)
        painted = _grey_bgr(grey).copy()
        painted[40:60, 30:200] = (0, 220, 230)
        blk = CO.measure_unmix(_grey_bgr(grey), painted, IDENTITY)
        assert blk["status"] == "abstained" and "dark field" in blk["reason"]
        assert blk["unmix"] is None

    def test_missing_pixels_abstain(self):
        blk = CO.measure_unmix(None, _bgr(green=_field(74)), IDENTITY)
        assert blk["status"] == "abstained" and blk["unmix"] is None

    def test_the_sentence(self):
        g = _field(75)
        blk = CO.measure_unmix(_bgr(green=g), _bgr(green=g, red=_field(76)), IDENTITY)
        assert "linear unmix" in CO.describe_unmix(blk)
        assert CO.describe_unmix({"status": "measured", "unmix": False}) == ""


class TestFieldOfView:
    def test_identity_and_a_half_resolution_copy_are_the_same_field(self):
        assert CO.field_of_view_error(None, (100, 100), (50, 50)) == 0.0
        half = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]
        assert CO.field_of_view_error(half, (200, 300), (100, 150)) == pytest.approx(0.0)

    def test_a_shifted_field_is_not(self):
        shifted = [[1.0, 0.0, 40.0], [0.0, 1.0, 0.0]]
        assert CO.field_of_view_error(shifted, (100, 100), (100, 100)) == pytest.approx(0.4)

    def test_an_unusable_fit_is_unmeasured(self):
        assert CO.field_of_view_error([[1, 0], [0, 1]], (10, 10), (10, 10)) is None


class TestUnmixDecisionNeedsTheSameFieldOfView:
    def test_geometry(self):
        from metascience_observatory_image_analysis.image_forensics import image_analysis as IA
        blk = {"status": "measured", "unmix": True, "fov_error": 0.01}
        up = {"flip": False, "rotation_deg": 0.0}
        assert IA._is_channel_unmix({"channel_unmix": blk, **up})
        # any scale: the corners decide
        assert IA._is_channel_unmix({"channel_unmix": blk, **up, "scale": 0.5})
        assert not IA._is_channel_unmix({"channel_unmix": {**blk, "fov_error": 0.38}, **up})
        assert not IA._is_channel_unmix({"channel_unmix": blk, **up, "flip": True})
        assert not IA._is_channel_unmix({"channel_unmix": blk, **up, "rotation_deg": 4.0})
        # unmeasured orientation / corners are not identity
        assert not IA._is_channel_unmix({"channel_unmix": blk})
        assert not IA._is_channel_unmix({"channel_unmix": {**blk, "fov_error": None}, **up})
        assert not IA._is_channel_unmix({"channel_unmix": {**blk, "unmix": False}, **up})
        assert not IA._is_channel_unmix({"channel_unmix": {"status": "abstained"}, **up})
        assert IA._is_channel_unmix({"channel_unmix": blk}, registered=True)


class TestARecolouredCopyIsNotAnUnmix:
    def test_one_field_tinted_green_and_red(self):
        """The red channel reproduces the green field perfectly -- and the
        red panel carries no green at all: recoloured, not a channel removed."""
        g = _field(80)
        blk = CO.measure_unmix(_bgr(green=g), _bgr(red=g), IDENTITY)
        assert blk["status"] == "measured" and blk["unmix"] is False
        # Refused by containment, and also by the photometric guard: a
        # recolouring is a pixel-wise function of the original.
        assert "recoloured" in blk["reason"] or "photometric" in blk["reason"]
        assert blk["paths"][0]["r_fit"] > 0.9 and blk["paths"][0]["r_contained"] < CO.UNMIX_MIN_CONTAINED_R


class TestAPhotometricCopyIsNotAnUnmix:
    """The regression gate's overlap bench, 2026-10-25: a two-colour
    micrograph beside its own gamma / contrast / JPEG copy passed every other
    test and was demoted -- a real duplication filed as an overlay."""

    def _two_colour(self):
        g, r = _field(90), _field(91)
        return _bgr(blue=(g * 0.15).astype(np.uint8), green=g, red=_add(r, (g * 0.4).astype(np.uint8)))

    @pytest.mark.parametrize("gamma", [0.7, 1.4])
    def test_a_gamma_copy(self, gamma):
        import cv2
        a = self._two_colour()
        lut = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** gamma), 0, 255).astype(np.uint8)
        blk = CO.measure_unmix(a, cv2.LUT(a, lut), IDENTITY)
        assert blk["unmix"] is not True, blk["reason"]

    def test_a_real_added_channel_still_counts(self):
        g = _field(92)
        blk = CO.measure_unmix(_bgr(green=g), _bgr(green=g, red=_field(93)), IDENTITY)
        assert blk["unmix"] is True
        assert blk["paths"][-1]["r_off_explained"] < CO.UNMIX_MAX_EXPLAINED_R
