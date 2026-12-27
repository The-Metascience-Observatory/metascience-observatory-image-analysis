"""Is one panel a single channel and the other that channel inside a merge?

The most common false positive on `internal collection` (Dan, 2026-09-14,
on `10.1128--jvi.00651-17` Figure 3): the grey `alpha-NSP2 488 nm` channel
beside the `Overlay` panel of the same row. The overlay CONTAINS the channel,
so the keypoints align, the grain correlates at r = 0.95, and every gate that
speaks to "same pixels or not" says the same pixels -- correctly. What those
gates cannot say is that a channel shown beside its own merge is the figure's
design. Three things in the detector were meant to and could not:

* the colour-angle demotion needs BOTH panels chromatic; `colour_direction`
  abstains on the grey one, so the case that defines the class is the one it
  cannot see;
* `_overlay_split` returns None for an achromatic panel -- the same hole;
* `channel_merge.measure` has the right idea but runs only inside the paid
  screening step, and correlates over the WHOLE warped overlap, where jvi's
  grey channel against the overlay's green reads 0.44. Inside the inlier box
  -- the region grain was measured in -- it reads 0.98.

So this module measures INSIDE THE MATCHED REGION, runs in the detector, and
writes a tri-state block on every pair: `measured` with the best channel's
correlation, or `abstained` with the reason. Absence is never "not an
overlay". The two small pixel helpers repeat `channel_merge`'s definitions on
purpose: that file's `code_sha` is part of the screening stamp, and editing
it would re-stamp every paid screen.

The decision -- demote, keep, tag -- lives in `image_analysis`, beside the
other demotions, with its threshold and the measurements behind it.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

#: A panel with at most this share of chromatic bright pixels is GREY.
GREY_MAX_CHROMA = 0.02
#: A panel with at least this share is COLOUR. Between the two: abstain.
COLOUR_MIN_CHROMA = 0.15
#: Channel spread (max - min over BGR) above which a pixel is chromatic.
CHROMA_SPREAD = 15
#: A channel holding at least this share of the panel's chromatic energy is
#: ACTIVE -- `channel_merge`'s definition, so the two measurements agree on
#: what "one channel" means.
ACTIVE_ENERGY_FRAC = 0.08
#: The region needs this many aligned pixels before a correlation is a
#: measurement rather than noise.
MIN_PIXELS = 512
#: ... and both series need this much spread.
MIN_STD = 8.0


def chromatic_fraction(bgr: np.ndarray, valid=None) -> Optional[float]:
    """Share of bright pixels whose channels disagree by more than
    `CHROMA_SPREAD`; None (abstain) under 256 bright pixels."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] != 3:
        return None
    bright = bgr.max(axis=2) > 25
    if valid is not None:
        bright &= valid
    if int(bright.sum()) < 256:
        return None
    spread = bgr.max(axis=2).astype(float) - bgr.min(axis=2)
    return float((spread[bright] > CHROMA_SPREAD).mean())


def active_channels(bgr: np.ndarray, valid=None) -> list[int]:
    """Indices (BGR order) of the channels carrying at least
    `ACTIVE_ENERGY_FRAC` of the chromatic EXCESS energy. Empty for a grey
    panel.

    Excess, not level. A channel's energy is what it holds ABOVE the pixel's
    minimum channel: the achromatic part of every pixel (the grey floor, the
    white scale bar and lettering, a JPEG colour cast) is subtracted before
    the sum. Scored by raw level, a DAPI-only panel read [blue, green, red]
    (energy ratio B 1.00 / G 0.21 / R 0.18) beside a DAPI+GFP merge that read
    the same three, and `measure` abstained for "no channel asymmetry" on
    five pairs of `10.1242/dev.134627` Figure 6 that were then filed as
    duplication evidence. Scored by excess the same panels read [blue]
    (G 0.05, R 0.01) and [blue, green] (G 0.36-0.43). MEASURED 2026-09-14
    on all three flagged pairs; the synthetic case is in
    `tests/test_channel_overlay.py::TestActiveChannelsUnderColourBleed`.
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] != 3:
        return []
    f = bgr.astype(float)
    chromatic = (f.max(axis=2) - f.min(axis=2)) > CHROMA_SPREAD
    if valid is not None:
        chromatic &= valid
    if not chromatic.any():
        return []
    excess = np.maximum(f - f.min(axis=2, keepdims=True), 0)[chromatic].sum(axis=0)
    return [int(i) for i in np.flatnonzero(excess > max(excess.max() * ACTIVE_ENERGY_FRAC, 1))]


_NAMES = ("blue", "green", "red")


def _abstain(reason: str, **extra: Any) -> dict:
    out = {"status": "abstained", "reason": reason, "roles": None,
           "single_side": None, "single_channel": None, "best_channel": None,
           "r_channel": None, "r_pearson": None, "r_lum": None, "region": None}
    out.update(extra)
    return out


def _avg_rank(x: np.ndarray) -> np.ndarray:
    """Average ranks with ties -- 8-bit intensities tie constantly, and
    ordinal ranks would add noise that depends on memory order."""
    if x.size >= 64:
        ix = x.astype(np.intp, copy=False)
        if ix.min() >= 0 and ix.max() < 256 and np.array_equal(x, ix):
            cnt = np.bincount(ix, minlength=256)
            start = np.cumsum(cnt) - cnt
            return (start + (cnt - 1) / 2.0)[ix]
    _u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.cumsum(cnt) - cnt
    return (start + (cnt - 1) / 2.0)[inv]


def _spearman_ranked(rx: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rx, _avg_rank(y))[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    return _spearman_ranked(_avg_rank(x), y)


def _align(a: np.ndarray, b: np.ndarray, affine: Any, *, flip: bool, box_b: Any,
           valid_a=None, valid_b=None):
    """A warped into B's frame, B (mirrored when `flip`), the valid mask and
    the region's name -- or a string saying why not. Shared by `measure` and
    `measure_reshow` so the two verdicts always read the same pixels."""
    import cv2
    if flip:
        b = np.ascontiguousarray(np.fliplr(b))
    target = (b.shape[1], b.shape[0])
    if affine is None:
        warped = cv2.resize(a, target, interpolation=cv2.INTER_AREA)
        valid = np.ones(b.shape[:2], bool)
        region = "identity"
        M = None
    else:
        M = np.asarray(affine, dtype=np.float64)
        if M.shape != (2, 3) or not np.isfinite(M).all():
            return "recorded affine is unusable"
        warped = cv2.warpAffine(a, M, target)
        valid = cv2.warpAffine(np.ones(a.shape[:2], np.uint8), M, target,
                               flags=cv2.INTER_NEAREST).astype(bool)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        region = "overlap"
    if valid_a is not None or valid_b is not None:
        from .sample_validity import aligned, resize_valid, neighborhood
        if M is None:
            va = resize_valid(valid_a, b.shape[:2])
            vb = valid_b[:, ::-1] if flip and valid_b is not None else valid_b
            if va is not None: valid &= va
            if vb is not None: valid &= vb
        else:
            valid &= neighborhood(aligned(valid_a, valid_b, M, a.shape[:2], b.shape[:2], flip=flip), 1)
    if box_b is not None:
        try:
            x0, y0, x1, y1 = (int(round(float(v))) for v in box_b)
            inside = np.zeros_like(valid)
            inside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
            if (valid & inside).sum() >= MIN_PIXELS:
                valid &= inside
                region = "inlier_box"
        except (TypeError, ValueError):
            pass
    return warped, b, valid, region


def measure(a_bgr: Optional[np.ndarray], b_bgr: Optional[np.ndarray],
            affine: Any = None, *, flip: bool = False,
            box_b: Any = None, valid_a=None, valid_b=None, audit=None) -> dict:
    """The block. `affine` maps A into B's frame (the detector's convention;
    B is mirrored first when `flip`); None means "no recorded fit" and A is
    resized onto B and compared at identity -- the tier-3 case. `box_b` is
    the inlier box in B's frame `[x0, y0, x1, y1]`; the correlation is taken
    inside it when given, over the whole aligned overlap otherwise.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('channels', valid_a, valid_b)
    try:
        import cv2
    except ImportError:
        return _abstain("cv2 unavailable")
    if a_bgr is None or b_bgr is None:
        return _abstain("colour pixels unavailable for "
                        + ("both panels" if a_bgr is None and b_bgr is None
                           else "one panel"))
    a, b = np.asarray(a_bgr), np.asarray(b_bgr)
    if a.ndim != 3 or b.ndim != 3 or a.shape[2] != 3 or b.shape[2] != 3:
        return _abstain("a panel is not three-channel")
    ca, cb = chromatic_fraction(a, valid_a), chromatic_fraction(b, valid_b)
    act_a, act_b = active_channels(a, valid_a), active_channels(b, valid_b)
    base = {"chroma_a": None if ca is None else round(ca, 3),
            "chroma_b": None if cb is None else round(cb, 3),
            "active_a": [_NAMES[i] for i in act_a],
            "active_b": [_NAMES[i] for i in act_b]}
    if ca is None or cb is None:
        return _abstain("too little foreground to read colour", **base)
    # ROLES. The whole question is asymmetry: one side carries one channel,
    # the other carries more. Two grey panels or two merges are not this
    # class, whatever else they are.
    if (ca <= GREY_MAX_CHROMA and cb >= COLOUR_MIN_CHROMA) or \
            (cb <= GREY_MAX_CHROMA and ca >= COLOUR_MIN_CHROMA):
        roles, single = "grey_vs_colour", ("A" if ca <= GREY_MAX_CHROMA else "B")
        single_channel = None
    elif len(act_a) == 1 and len(act_b) > 1:
        roles, single, single_channel = "single_vs_multi", "A", act_a[0]
    elif len(act_b) == 1 and len(act_a) > 1:
        roles, single, single_channel = "single_vs_multi", "B", act_b[0]
    else:
        return _abstain("no channel asymmetry: "
                        + (f"chroma {ca:.2f} vs {cb:.2f}, active channels "
                           f"{base['active_a']} vs {base['active_b']}"), **base)

    aligned_ = _align(a, b, affine, flip=flip, box_b=box_b, valid_a=valid_a, valid_b=valid_b)
    if isinstance(aligned_, str):
        return _abstain(aligned_, roles=roles, **base)
    warped, b, valid, region = aligned_
    if audit is not None and (valid_a is not None or valid_b is not None):
        audit(valid, 'insufficient_nontext_support' if int(valid.sum()) < MIN_PIXELS else None)
    single_img, colour_img = (warped, b) if single == "A" else (b, warped)
    if int(valid.sum()) < MIN_PIXELS:
        return _abstain(f"only {int(valid.sum())} aligned pixels in the {region}",
                        roles=roles, single_side=single, region=region, **base)
    # THE MERGE MUST BE COLOURED WHERE THE MATCH IS. A grey micrograph
    # embedded in a colourful whole figure reads as "grey vs colour" on the
    # whole-panel numbers, and inside the matched region both sides are
    # grey: that is a grey image shown twice, which is exactly what this
    # module must NOT clear (`10.1128--jvi.00651-17` Fig 10C vs Fig 7:
    # region chroma 0.006 / 0.009 while the whole figure reads 0.66).
    region_chroma = chromatic_fraction(colour_img[valid][None, :, :])
    if region_chroma is None or region_chroma < COLOUR_MIN_CHROMA:
        return _abstain("the matched region of the colour panel is itself grey "
                        f"(chroma {0.0 if region_chroma is None else region_chroma:.2f})",
                        roles=roles, single_side=single, region=region,
                        region_chroma=None if region_chroma is None else round(region_chroma, 3),
                        **base)
    if single_channel is None:
        series = single_img.mean(axis=2)
    else:
        series = single_img[:, :, single_channel].astype(float)
    x = series[valid]
    if float(x.std()) < MIN_STD:
        return _abstain("the single channel is flat inside the region",
                        roles=roles, single_side=single, region=region, **base)
    # SPEARMAN, not Pearson: a merge is re-encoded, contrast-stretched and
    # usually JPEG'd, and a rank correlation is blind to any monotone
    # remapping of intensity. MEASURED 2026-09-14 inside the inlier box:
    # jvi Fig 3 grey vs Overlay 0.95 (Pearson 0.98); elife.62155 green-only
    # vs green+red 0.85 (Pearson 0.79); j.cell.2021.08.002 LAMP-1 vs merge
    # 0.77 (Pearson 0.45 -- the one Pearson lost). Pearson is kept in the
    # block for the record.
    corr: dict[str, Optional[float]] = {}
    pearson: dict[str, Optional[float]] = {}
    rx = _avg_rank(x)
    for i, name in enumerate(_NAMES):
        y = colour_img[:, :, i][valid].astype(float)
        if float(y.std()) >= MIN_STD:
            corr[name] = round(_spearman_ranked(rx, y), 3)
            pearson[name] = round(float(np.corrcoef(x, y)[0, 1]), 3)
        else:
            corr[name] = pearson[name] = None
    lum = colour_img.mean(axis=2)[valid]
    r_lum = round(_spearman_ranked(rx, lum), 3) if float(lum.std()) >= MIN_STD else None
    measured = {k: v for k, v in corr.items() if v is not None}
    if not measured:
        return _abstain("no channel of the colour panel varies inside the region",
                        roles=roles, single_side=single, region=region, **base)
    best = max(measured, key=measured.get)
    return {"status": "measured", "reason": "",
            "roles": roles, "single_side": single,
            "single_channel": None if single_channel is None else _NAMES[single_channel],
            "best_channel": best, "r_channel": measured[best],
            "r_pearson": pearson[best], "r_lum": r_lum,
            "correlations": corr, "region": region,
            "region_chroma": round(region_chroma, 3),
            "n_pixels": int(valid.sum()), **base}


#: A channel holding at least this share of a side's strongest channel's
#: excess energy INSIDE THE MATCHED REGION is present on that side.
RESHOW_PRESENT_SHARE = ACTIVE_ENERGY_FRAC
#: A present channel is EXCLUSIVE to one side when the other side's share of
#: it is at most this fraction of the carrying side's share. The safety knob:
#: loosened, a marker at partial strength counts as "absent", drops out of the
#: shared set, and a reused DAPI field under a different marker would clear on
#: the DAPI alone. MEASURED 2026-09-29 on the 145 deduplicated masliah_subset
#: labels (replay, text masks off): 0.25 / 0.33 / 0.50 demote 23 / 31 / 36 of
#: 58 overlay FPs at r >= 0.70, and 0 of 9 true issues at every setting --
#: those are protected by registration and colour, so this bound guards the
#: class the labels do not contain. Kept at 0.33.
RESHOW_ABSENT_RATIO = 0.33
#: Every channel present on both sides must reproduce at this rank r.
RESHOW_MIN_R = 0.70
#: A side whose strongest channel carries less mean excess than this (8-bit
#: levels per pixel) is grey inside the region -- `measure`'s business.
RESHOW_MIN_EXCESS = 2.0
#: Mean per-pixel minimum channel (8-bit) above which a side sits on a GREY
#: backdrop and channels are correlated by chromatic excess, not level.
#: MEASURED 2026-09-30 on the labelled masliah_subset pairs: overlay FPs
#: (dark-field fluorescence) <= 45.8, brightfield / template-map pairs
#: >= 66.5; set in the gap.
RESHOW_DARK_FLOOR = 55.0


def measure_reshow(a_bgr: Optional[np.ndarray], b_bgr: Optional[np.ndarray],
                   affine: Any = None, *, flip: bool = False, box_b: Any = None,
                   valid_a=None, valid_b=None) -> dict:
    """Is one panel the same field as the other with a channel added or
    removed? Channel by channel, INSIDE THE MATCHED REGION.

    `measure` answers only "one channel (or grey) beside a merge", judged on
    the whole panel. Dan's 2026-09-29 labels on masliah_subset showed the
    class is wider: 43 of 48 `false_positive_overlay` pairs abstained there
    as "no channel asymmetry" -- green+DAPI beside the triple merge, a green
    panel with a JPEG blue cast beside green+red, DAPI+GFP beside DAPI+RFP.
    What they share is visible per channel in the region: every channel both
    sides carry reproduces, and at least one channel is carried by one side
    only.

    The verdict is deliberately narrow in the other direction. A channel that
    BOTH sides carry and that does NOT reproduce is the reused-field
    signature -- the same nuclei under a different marker -- and it is what
    true issue `10.1074/jbc.m115.678185` IMGDUP-47 shows (green in both,
    uncorrelated). That is `reshow: False`, never a clearance. So is a pair
    with no exclusive channel (the same merge twice) and a pair with no
    shared channel (green-only vs red-only: co-localisation and a recoloured
    copy look alike here).

    Tri-state: `measured` with `reshow` True/False and the reason, or
    `abstained`. The geometry and same-figure conditions are the caller's.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('channels', valid_a, valid_b)
    out: dict[str, Any] = {"status": "abstained", "reshow": None, "reason": "",
                           "region": None, "shares_a": None, "shares_b": None,
                           "shared": [], "exclusive_a": [], "exclusive_b": [],
                           "correlations": {}, "pearson": {}, "n_pixels": None}
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {**out, "reason": "cv2 unavailable"}
    if a_bgr is None or b_bgr is None:
        return {**out, "reason": "colour pixels unavailable"}
    a, b = np.asarray(a_bgr), np.asarray(b_bgr)
    if a.ndim != 3 or b.ndim != 3 or a.shape[2] != 3 or b.shape[2] != 3:
        return {**out, "reason": "a panel is not three-channel"}
    aligned_ = _align(a, b, affine, flip=flip, box_b=box_b, valid_a=valid_a, valid_b=valid_b)
    if isinstance(aligned_, str):
        return {**out, "reason": aligned_}
    warped, b, valid, region = aligned_
    n = int(valid.sum())
    out.update(region=region, n_pixels=n)
    if n < MIN_PIXELS:
        return {**out, "reason": f"only {n} aligned pixels in the {region}"}

    def excess(img: np.ndarray) -> np.ndarray:
        f = img[valid].astype(float)
        return np.maximum(f - f.min(axis=1, keepdims=True), 0).mean(axis=0)

    ea, eb = excess(warped), excess(b)
    if ea.max() < RESHOW_MIN_EXCESS or eb.max() < RESHOW_MIN_EXCESS:
        return {**out, "reason": "a side is grey inside the region "
                f"(max mean excess {ea.max():.1f} vs {eb.max():.1f})"}
    sa, sb = ea / ea.max(), eb / eb.max()
    out.update(shares_a={nm: round(float(v), 3) for nm, v in zip(_NAMES, sa)},
               shares_b={nm: round(float(v), 3) for nm, v in zip(_NAMES, sb)})
    shared, only_a, only_b = [], [], []
    for i, nm in enumerate(_NAMES):
        pa, pb = sa[i] >= RESHOW_PRESENT_SHARE, sb[i] >= RESHOW_PRESENT_SHARE
        if pa and sb[i] <= RESHOW_ABSENT_RATIO * sa[i]:
            only_a.append(nm)
        elif pb and sa[i] <= RESHOW_ABSENT_RATIO * sb[i]:
            only_b.append(nm)
        elif pa and pb:
            shared.append(nm)
    # WHAT TO CORRELATE depends on the backdrop. On a GREY backdrop
    # (brightfield, a template brain) every raw channel carries the same grey
    # structure, so raw channels "reproduce" whatever colour sits on top --
    # MEASURED 2026-09-30, pnas.2411492122 IMGDUP-15: one brightfield field
    # with a red band in A and yellow blobs in B read "shared red r=0.93" --
    # and there the CHROMATIC EXCESS (channel minus the pixel's minimum
    # channel) is the signal. On a DARK fluorescence field the raw channel is
    # the signal, and excess is diluted wherever DAPI overlaps it (7 of the
    # labelled overlay FPs fell to r 0.39-0.69 under excess). The floor --
    # the mean per-pixel minimum -- separates the two cleanly on the
    # 2026-09-29 labels: every overlay FP <= 45.8, every grey-backdrop pair
    # >= 66.5.
    fa = warped[valid].astype(float)
    fb = b[valid].astype(float)
    floor_a, floor_b = float(fa.min(axis=1).mean()), float(fb.min(axis=1).mean())
    grey_backdrop = max(floor_a, floor_b) > RESHOW_DARK_FLOOR
    if grey_backdrop:
        xa = np.maximum(fa - fa.min(axis=1, keepdims=True), 0)
        xb = np.maximum(fb - fb.min(axis=1, keepdims=True), 0)
    else:
        xa, xb = fa, fb
    out.update(floor_a=round(floor_a, 1), floor_b=round(floor_b, 1),
               correlated="chromatic_excess" if grey_backdrop else "channel_level")
    corr: dict[str, Optional[float]] = {}
    pear: dict[str, Optional[float]] = {}
    for nm in shared:
        i = _NAMES.index(nm)
        x, y = xa[:, i], xb[:, i]
        if float(x.std()) >= MIN_STD and float(y.std()) >= MIN_STD:
            corr[nm] = round(_spearman(x, y), 3)
            pear[nm] = round(float(np.corrcoef(x, y)[0, 1]), 3)
        else:
            corr[nm] = pear[nm] = None
    out.update(status="measured", shared=shared, exclusive_a=only_a, exclusive_b=only_b,
               correlations=corr, pearson=pear)
    if not shared:
        return {**out, "reshow": False, "reason": "no channel present on both sides"}
    # A shared channel that is FLAT on a side (a uniform cast, std under
    # MIN_STD) carries no structure to reproduce; it is set aside, but at
    # least one shared channel must still be measured and reproduce.
    measured = [nm for nm in shared if corr[nm] is not None]
    if not measured:
        return {**out, "reshow": False,
                "reason": f"shared channel(s) {shared} flat on a side"}
    weak = [nm for nm in measured if corr[nm] < RESHOW_MIN_R]
    if weak:
        return {**out, "reshow": False,
                "reason": "shared channel(s) do not reproduce: "
                + ", ".join(f"{nm} r={corr[nm]:.2f}" for nm in weak)}
    if not (only_a or only_b):
        return {**out, "reshow": False, "reason": "no channel carried by one side only"}
    return {**out, "reshow": True,
            "reason": ("shared " + ", ".join(f"{nm} r={corr[nm]:.2f}" for nm in measured)
                       + "; only in A: " + (", ".join(only_a) or "none")
                       + "; only in B: " + (", ".join(only_b) or "none"))}


#: A pixel is OFF a colour subspace when its BGR vector lies farther than
#: this (8-bit levels) from it.
UNMIX_OFF_LEVELS = 40.0
#: The single side may have at most this share of its region pixels off its
#: own subspace (annotation marks, JPEG fringes).
UNMIX_SINGLE_MAX_OFF = 0.02
#: The merge side needs at least this share of its region pixels off the
#: single side's subspace, at least `UNMIX_MERGE_RATIO` times the single
#: side's share, and at least `UNMIX_MERGE_MIN_PIXELS` such pixels. Counted
#: by PIXELS, not mean energy, so a merge whose extra channel is a few puncta
#: still carries it. The ratio is the guard against the true-duplicate
#: class: the same merge shown twice has the same off-subspace share on both
#: sides (MEASURED 2026-10-24 on the true issues of the frozen set that pass
#: the geometry: 0.0169 vs 0.0175, 0.0161 vs 0.0163, 0.0080 vs 0.0081).
UNMIX_MERGE_MIN_OFF = 0.003
UNMIX_MERGE_RATIO = 3.0
UNMIX_MERGE_MIN_PIXELS = 40
#: The single side's content must be reproduced by a linear unmix of the
#: merge's channels at this Pearson multiple correlation. MEASURED 2026-10-24
#: (frozen set, dev split): 0.70 / 0.80 / 0.85 demote 209 / 201 / 185 of 294
#: overlay false positives, 0 of 86 true issues at each.
UNMIX_MIN_R = 0.80
#: ... and the other side must CONTAIN the single side's colour: its own
#: projection onto the single side's subspace must already reproduce the
#: single side at this Pearson r. Without it a recoloured copy -- one field
#: tinted green in one figure and red in another -- passes the unmix
#: trivially (the red channel IS the green field), which is the shape
#: `measure_reshow` refuses as "no channel present on both sides". MEASURED
#: 2026-10-24 on the frozen set: 0 / 0.3 / 0.5 / 0.6 keep 263 / 258 / 253 /
#: 249 of 399 overlay FPs demoted, 0 of 115 true issues at each; a recoloured
#: copy reads ~0.
UNMIX_MIN_CONTAINED_R = 0.30
#: ... and the other side's extra colour must NOT be a function of the single
#: side's own pixels. A gamma, contrast or JPEG copy of a two-colour
#: micrograph pushes a few percent of its pixels just off the original's
#: colour plane, and then every test above passes -- it IS the same image --
#: and a real duplication is demoted as an overlay (the regression gate's
#: overlap bench lost 5 true positives that way on 2026-10-25). The off-plane
#: residual is fitted from a quadratic in the single side's channels; Pearson
#: r at or above this means a photometric copy. MEASURED 2026-10-25: the 46
#: photometric copies of the 400-panel overlap pool that passed the other
#: tests read 0.78-1.00 (median 0.97); the 242 labelled overlay demotions read
#: median 0.47, and 182 of them are under 0.70.
UNMIX_MAX_EXPLAINED_R = 0.70
#: Both sides must sit on a DARK field (mean per-pixel minimum channel, 8-bit),
#: the same floor as `RESHOW_DARK_FLOOR`. On a grey or brightfield backdrop the
#: "one hue plus extra colour" shape is also a photograph with colour painted
#: on -- region outlines on one grey section, a culture dish with and without
#: stained colonies, bioluminescence over one mouse photograph -- which is not
#: a channel overlay and stays a human's call (8 of 49 unlabelled lead_b
#: demotions before this floor; it costs 14 of 277 labelled overlay FPs).
UNMIX_DARK_FLOOR = RESHOW_DARK_FLOOR


def _colour_basis(x: np.ndarray, k: int) -> np.ndarray:
    """The top-`k` uncentred principal colour directions of the bright
    pixels (columns, BGR). Uncentred on purpose: a fluorescence channel is a
    DIRECTION from black, and a hue is what the single side must keep."""
    bright = x.max(axis=1) > 30
    y = x[bright] if int(bright.sum()) >= 64 else x
    _w, v = np.linalg.eigh(y.T @ y)
    return v[:, ::-1][:, :k]


def _off_subspace(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x - (x @ basis) @ basis.T, axis=1)


def field_of_view_error(affine: Any, shape_a, shape_b) -> Optional[float]:
    """How far A's four corners land from B's under the recorded fit, as the
    largest share of B's width or height. 0 at identity (no recorded fit);
    None when the fit is unusable. Any SCALE passes when the corners agree: a
    whole panel reproduced at half resolution is the same field of view, and
    `_same_framing`'s 0.98-1.02 scale window missed 17 labelled overlays that
    were exactly that (0.50, 2.01, 0.89-1.05; 2026-10-24)."""
    if affine is None:
        return 0.0
    m = np.asarray(affine, dtype=np.float64)
    if m.shape != (2, 3) or not np.isfinite(m).all():
        return None
    h, w = shape_a[:2]
    hb, wb = shape_b[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ m.T
    target = np.array([[0, 0], [wb, 0], [0, hb], [wb, hb]], float)
    return float(np.max(np.abs(corners - target) / np.array([wb, hb], float)))


def measure_unmix(a_bgr: Optional[np.ndarray], b_bgr: Optional[np.ndarray],
                  affine: Any = None, *, flip: bool = False, box_b: Any = None,
                  valid_a=None, valid_b=None) -> dict:
    """Is one side's colour content the other's with colour removed? Judged
    in COLOUR SPACE, inside the matched region, on a dark field.

    `measure` needs the single side to be grey or ONE BGR channel, and
    `measure_reshow` judges each BGR channel by its MEAN share and its own
    rank correlation. Dan's labels (803-case frozen set, 2026-10-24) showed
    why the two together cleared only 90 of 399 measured overlay false
    positives:

    * pseudocolour -- a yellow-green, orange, cyan or purple single channel,
      or green with a JPEG blue cast, reads as two channels, one of which
      "does not reproduce";
    * sparse extra channels -- puncta, a few nuclei -- never reach a mean
      share, so no channel is "carried by one side only";
    * marker leakage -- the merge's green also carries an orange marker's
      green, so channel-for-channel correlation falls to 0.4-0.6;
    * a grey channel drawn WHITE in the merge matches no single channel.

    So: the single side is a colour SUBSPACE -- one hue (k=1) or one plane
    of two colours (k=2) -- with almost no pixel off it; the other side has
    pixels off it (COUNTED, so puncta count); and the single side's content
    is reproduced by a LINEAR UNMIX of the other side's channels plus their
    minimum (the white component), Pearson multiple R >= `UNMIX_MIN_R` for
    every channel it carries. A merge is additive, so the merge minus a
    channel is a linear function of what is left.

    It refuses what `measure_reshow` refuses, for the same reasons: the same
    merge twice (equal off-subspace shares -- the ratio guard), the same image
    after a gamma/contrast/JPEG change (its extra colour is predicted by the
    single side's pixels -- `UNMIX_MAX_EXPLAINED_R`), a reused
    field under a marker of another colour (that marker is not reproduced),
    and anything off a dark field (`UNMIX_DARK_FLOOR`). Geometry and the
    same-figure condition are the caller's; the block records `fov_error`.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('channels', valid_a, valid_b)
    out: dict[str, Any] = {"status": "abstained", "unmix": None, "reason": "",
                           "region": None, "n_pixels": None, "fov_error": None,
                           "floor_a": None, "floor_b": None, "paths": []}
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {**out, "reason": "cv2 unavailable"}
    if a_bgr is None or b_bgr is None:
        return {**out, "reason": "colour pixels unavailable"}
    a, b = np.asarray(a_bgr), np.asarray(b_bgr)
    if a.ndim != 3 or b.ndim != 3 or a.shape[2] != 3 or b.shape[2] != 3:
        return {**out, "reason": "a panel is not three-channel"}
    fov = field_of_view_error(affine, a.shape, b.shape)
    out["fov_error"] = None if fov is None else round(fov, 4)
    aligned_ = _align(a, b, affine, flip=flip, box_b=box_b, valid_a=valid_a, valid_b=valid_b)
    if isinstance(aligned_, str):
        return {**out, "reason": aligned_}
    warped, b, valid, region = aligned_
    n = int(valid.sum())
    out.update(region=region, n_pixels=n)
    if n < MIN_PIXELS:
        return {**out, "reason": f"only {n} aligned pixels in the {region}"}
    xa, xb = warped[valid].astype(float), b[valid].astype(float)
    floor_a, floor_b = float(xa.min(axis=1).mean()), float(xb.min(axis=1).mean())
    out.update(floor_a=round(floor_a, 1), floor_b=round(floor_b, 1))
    if max(floor_a, floor_b) > UNMIX_DARK_FLOOR:
        return {**out, "reason": f"not a dark field (mean channel floor {floor_a:.0f} / {floor_b:.0f})"}
    out["status"] = "measured"
    tried: list[dict] = []
    # k=1 (one hue) first: it is the stricter reading of "a single channel".
    for k in (1, 2):
        for single, merge, name in ((xa, xb, "A"), (xb, xa, "B")):
            basis = _colour_basis(single, k)
            rs, rm = _off_subspace(single, basis), _off_subspace(merge, basis)
            fs = float((rs > UNMIX_OFF_LEVELS).mean())
            fm = float((rm > UNMIX_OFF_LEVELS).mean())
            nm = int((rm > UNMIX_OFF_LEVELS).sum())
            if not (fs <= UNMIX_SINGLE_MAX_OFF and nm >= UNMIX_MERGE_MIN_PIXELS
                    and fm >= max(UNMIX_MERGE_MIN_OFF, UNMIX_MERGE_RATIO * fs)):
                continue
            keep = rs <= UNMIX_OFF_LEVELS      # the single side's own marks out
            if int(keep.sum()) < MIN_PIXELS:
                continue
            design = np.column_stack([merge, merge.min(axis=1), np.ones(len(merge))])[keep]
            if k == 1:
                targets = [(single @ basis[:, 0])[keep]]
            else:   # every channel of the single side that carries structure
                ex = np.maximum(single - single.min(axis=1, keepdims=True), 0).mean(axis=0)
                share = ex / max(float(ex.max()), 1e-9)
                targets = [single[keep][:, i] for i in range(3) if share[i] >= ACTIVE_ENERGY_FRAC]
            # The other side's own content IN the single side's subspace,
            # in the same coordinates as each target.
            if k == 1:
                contained = [(merge @ basis[:, 0])[keep]]
            else:
                inside = (merge @ basis) @ basis.T
                contained = [inside[keep][:, i] for i in range(3) if share[i] >= ACTIVE_ENERGY_FRAC]
            fits, held = [], []
            for s, c in zip(targets, contained):
                if float(s.std()) < MIN_STD:
                    fits = []
                    break
                coef, *_ = np.linalg.lstsq(design, s, rcond=None)
                fits.append(float(np.corrcoef(s, design @ coef)[0, 1]))
                held.append(float(np.corrcoef(s, c)[0, 1]) if float(c.std()) > 1e-9 else 0.0)
            if not fits:
                continue
            off_px = rm[rm > UNMIX_OFF_LEVELS]
            # Is the extra colour a FUNCTION of the single side's pixels (a
            # gamma / contrast / JPEG copy) rather than an added channel?
            q = single / 255.0
            poly = np.column_stack([q, q ** 2, q[:, [0]] * q[:, [1]], q[:, [0]] * q[:, [2]],
                                    q[:, [1]] * q[:, [2]], np.ones(len(q))])
            pc, *_ = np.linalg.lstsq(poly, rm, rcond=None)
            r_explained = (float(np.corrcoef(rm, poly @ pc)[0, 1])
                           if float(rm.std()) > 1e-9 else 1.0)
            path = {"k": k, "single_side": name, "off_single": round(fs, 4),
                    "off_merge": round(fm, 4), "n_off_merge": nm, "r_fit": round(min(fits), 3),
                    "r_contained": round(min(held), 3),
                    "off_strength_p50": round(float(np.percentile(off_px, 50)), 1),
                    "off_strength_p90": round(float(np.percentile(off_px, 90)), 1),
                    "r_off_explained": round(r_explained, 3)}
            tried.append(path)
            if (path["r_fit"] >= UNMIX_MIN_R and path["r_contained"] >= UNMIX_MIN_CONTAINED_R
                    and path["r_off_explained"] < UNMIX_MAX_EXPLAINED_R):
                return {**out, "unmix": True, "paths": tried, "single_side": name,
                        "reason": (f"panel {name} is {'one hue' if k == 1 else 'two colours'} "
                                   f"({fs:.1%} of the region off it), the other panel carries "
                                   f"colour off it ({fm:.1%}, {nm} px), and a linear unmix of "
                                   f"the other panel's channels reproduces panel {name} at "
                                   f"r = {path['r_fit']:.2f}")}
    if not tried:
        return {**out, "unmix": False, "paths": tried,
                "reason": "no side is one hue or one colour plane with extra colour on the other"}
    best = max(tried, key=lambda p: (p["r_fit"] >= UNMIX_MIN_R, p["r_fit"]))
    if best["r_fit"] >= UNMIX_MIN_R and best["r_off_explained"] >= UNMIX_MAX_EXPLAINED_R:
        return {**out, "unmix": False, "paths": tried,
                "reason": (f"the other panel's extra colour is a function of panel "
                           f"{best['single_side']}'s own pixels (r = {best['r_off_explained']:.2f}, "
                           f"at or over {UNMIX_MAX_EXPLAINED_R}): a photometric copy "
                           "(gamma, contrast, re-encoding), not a channel added")}
    if best["r_fit"] >= UNMIX_MIN_R:
        return {**out, "unmix": False, "paths": tried,
                "reason": (f"the unmix reproduces panel {best['single_side']} (r = {best['r_fit']:.2f}) "
                           f"but the other panel does not carry its colour (r = {best['r_contained']:.2f}, "
                           f"under {UNMIX_MIN_CONTAINED_R}): a recoloured copy, not a channel removed")}
    return {**out, "unmix": False, "paths": tried,
            "reason": f"best unmix r = {best['r_fit']:.2f} (k={best['k']}), under {UNMIX_MIN_R}"}


def describe_unmix(block: Any) -> str:
    """One sentence, empty unless the block said `unmix`."""
    if not isinstance(block, dict) or block.get("unmix") is not True:
        return ""
    return ("In colour space, inside the matched region: " + str(block.get("reason"))
            + " -- one panel is the other with colour removed.")


def describe(block: Any) -> str:
    """One sentence for an exhibit or a finding; empty when there is nothing
    measured to say."""
    if not isinstance(block, dict) or block.get("status") != "measured":
        return ""
    single = block.get("single_side")
    what = ("a grey single channel" if block.get("roles") == "grey_vs_colour"
            else f"a {block.get('single_channel')}-only channel")
    other = "B" if single == "A" else "A"
    n_other = len(block.get("active_b" if single == "A" else "active_a") or [])
    return (f"Panel {single} is {what} and panel {other} a merge of "
            f"{n_other} channels; the merge's {block.get('best_channel')} "
            f"channel reproduces the single channel at rank r = "
            f"{block.get('r_channel'):.2f} inside the "
            f"{'matched region' if block.get('region') == 'inlier_box' else 'aligned overlap'}.")
