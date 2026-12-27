"""
Dense-field copy-move detection WITHIN one image: a SECOND ENGINE for tier 5.

`copy_move.py` is the engine in production. This is an alternative one, opt-in,
and it exists because `copy_move.py` was measured at effectively no recall and
the cause was structural rather than a threshold.

WHAT THE MEASUREMENT SAID. `docs/datasets/clone-tier-recall-2026-09-11.md`:
BioFors IDD Blot/Gel, 74 positives -- 4.1% localised (1.4% under the strict
two-different-boxes-on-two-different-regions rule), 52.7% never searched at all;
Masliah 0 of 26 alleged clone figures. And tuning is not the lever: localised
recall plateaus at 13.5% under every threshold combination tried while the fire
rate goes 3.3% -> 20.3%.

WHY THIS ALGORITHM AND NOT A BETTER-TUNED VERSION OF THAT ONE. The production
engine takes candidate TRANSLATIONS from the peaks of the image's
autocorrelation, then confirms one of them with a local NCC mask. Four
consequences, each measured:

  * only ~12 global translation hypotheses are ever tested, so a duplication
    whose offset is not an autocorrelation peak cannot be found at all;
  * translation only -- a rotated, scaled or mirrored paste is structurally
    invisible (RSIID: "rot90/flip90 nearly all missed");
  * the verifier is mean NCC >= 0.85 over the matched mask, and that is the
    measured point of failure. Handed the TRUE offset, it confirms 27% of real
    duplications, and its NCC field covers a median 11% of a real duplicated
    region;
  * `detect_copy_move` refuses `min(side) < 64` outright and requires a
    displacement of 64 px measured after downscaling. 39 of those 74 BioFors
    positives have a side under 64 px; the median positive is 58 px tall.

The dense-field method answers all four differently. It computes a descriptor at
EVERY pixel, finds each pixel's nearest neighbour elsewhere in the same image,
and then asks not "do these two regions correlate?" but "is this field of
offsets locally AFFINE?" -- a copied region drags a smoothly varying offset
field with it, while coincidental matches point everywhere. Because the
descriptors are magnitudes of Zernike moments they are rotation-invariant, and
because the fit is affine rather than a single translation, scale and reflection
are recovered rather than missed. There is no keypoint step, so low-texture blot
membrane is searched like anything else.

Method: Cozzolino, Poggi and Verdoliva, "Efficient Dense-Field Copy-Move Forgery
Detection", IEEE TIFS 2015 (10.1109/TIFS.2015.2455334), with the approximate
nearest-neighbour field of Barnes et al., "PatchMatch", SIGGRAPH 2009.

NOTHING IS VENDORED. The reference packaging of this method (ELIS/SILA) is
AGPL-3.0 with additional terms over a GRIP-UNINA component whose own licence
forbids commercial use, and its PatchMatch core is a compiled cpython-38
extension. The equations below are the published ones,
written here in our own structure on numpy and scipy primitives; nothing was
copied, and the reference is used only as a measuring stick.

MEASURED CEILING, 2026-09-12 (`docs/datasets/clone-dense-reference-2026-09-12.md`).
The reference implementation, run unmodified on the same BioFors IDD images
through the same instrument as our engine: Blot/Gel 25 of 74 localised (33.8%)
against our 1, refusing nothing where we refuse 47; Microscopy 9 vs 2;
Macroscopy 7 vs 2. On the 324 negatives our engine actually searches it fired
9.6% against our 10.8% -- more recall at a lower fire rate, not a trade. That is
the number this module is trying to reach, and the reason it was written.

WHAT THIS MODULE THEN MEASURED, same instrument, same images
(`docs/datasets/clone-dense-engine-2026-09-12.md`): **32 of 74 localised
(43.2%) against the reference's 26 and the production engine's 1** -- but at
**9.8% fire rate on the 1,128 searched negatives against the reference's 4.8%**.
More recall and twice the noise, which is a trade and not a win. The extra
fires are one named class, drawn and counted: a smooth saturated band matching
itself along its own length or the identical band one lane over. Under the
recall-first policy that is "needs a human look", not an obvious class a rule
can remove.

AND THE THING THAT BLOCKS WIRING. Real hits fed through the existing tier-5
consumers are REFUSED 9 times in 10 by `image_analysis._tier5_region_gate`,
six of those refusals correct localisations -- `bbox_is_a_sub_panel` caps a box
at 25% of area or 40% of a span, and two of six duplicated lanes is most of a
blot. Those eleven rules were calibrated on the production engine's small tight
boxes. Wiring this behind them unchanged would produce ZERO findings with every
test still green, so they need their own calibration pass first. The full
record is in that doc; do not put it here.

WHAT IS STILL UNMEASURED, AND IT IS THE IMPORTANT PART. BioFors ships
PRE-CROPPED SINGLE PANELS. Production tier 5 runs on panels harvested out of
PDFs, where the dominant false-positive class is the figure's own layout --
montage pitch, chart furniture, shared plot templates, repeated legends. Five
calibration passes in `copy_move.py` fought exactly that, and none of this says
the dense field survives it. So this engine ships opt-in, behind the same eleven
`image_analysis._tier5_region_gate` rules, and is not a default anywhere until
its fire rate is measured on Masliah and the composites negatives.

Pure numpy + scipy, both hard dependencies, so this runs wherever the production
engine runs -- no OpenCV, no scikit-learn, no numba.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

# Reused from the production engine. IMPORTING a module does not change its
# bytes, so this costs nothing in `retain.detector_fingerprint()` -- it is
# EDITING `copy_move.py` that invalidates every retained sweep. Sharing the
# panel-kind cut and the flatness measure also keeps the two engines answering
# "is this a chart?" the same way, which a second copy would not.
from .copy_move import (          # noqa: F401  (re-exported deliberately)
    _downscale,
    _flat_fraction,
    _is_layout_pitch,
    classify_panel_kind,
)

# ---------------------------------------------------------------------------
# Tunables. Every default here is provisional until the calibration pass in
# `docs/datasets/`; where a value differs from the production engine's the
# reason is the measurement that motivated this module.
# ---------------------------------------------------------------------------

#: Work at or below this long side, as the production engine does. The cost is
#: linear in pixels and the descriptor is a 12 px window, so downscaling past
#: this buys speed at the price of small clones.
_MAX_SIDE = 900

#: Descriptor window, in pixels, and the Zernike order computed over it. Order 5
#: gives 12 (n, m) pairs with m >= 0; |Z_nm| for negative m is identical, so
#: only m >= 0 is computed.
#:
#: THE WINDOW MUST BE ODD, and this is not a style preference. An even window
#: puts the unit disk's centre between four pixels, and `fftconvolve(mode=
#: "same")` then aligns the response half a pixel off -- which destroys the
#: rotation invariance that is the entire reason for using Zernike magnitudes.
#: MEASURED (`tests/test_copy_move_dense.py::TestTheDescriptorIsRotationInvariant`)
#: as mean |feat(rot90(x)) - rot90(feat(x))| over the feature standard
#: deviation: diameters 9, 11, 13, 15 and 17 all give 0.0000, and diameter 12
#: gives 0.85 -- i.e. no invariance at all. The reference implementation this
#: method was measured against defaults to 12, so it is searching for rotated
#: copies with a descriptor that does not survive rotation.
_DIAMETER = 13
_ZM_ORDER = 5

#: Slow shading -- a membrane gradient, uneven illumination -- is not structure
#: a paste copies, and it dominates the low-order moments if left in.
_HIPASS_SIGMA = 2.0

#: HOW FAR A COPY MUST HAVE MOVED. The production engine requires 64 px AFTER
#: downscaling, and that single gate is the largest measured coverage loss in
#: the tier: 39 of 74 BioFors blot positives are refused before any search, on
#: images whose median height is 58 px. A dense field does not need the
#: separation that an autocorrelation peak search needs, so this is the
#: descriptor window plus a margin -- lane-to-lane on a small blot is tens of
#: pixels, not hundreds.
_MIN_OFFSET_PX = 12

#: Nearest-neighbour field search effort. Plain vectorised propagation moves
#: information one pixel per pass, which is why the jump distances halve
#: (jump flooding) instead: a match found anywhere reaches the whole image in
#: log2(side) passes rather than side passes.
_PM_RANDOM_CANDIDATES = 2
_PM_SEED = 20260912

#: Radius of the median filter on the OFFSET field. Removes isolated wrong
#: matches without moving a genuine region's offsets, which are locally constant.
_REGULARISE_RADIUS = 2

#: Radius of the disk the local affine model is fitted over, and the residual
#: it must not exceed. The residual is a SUM of squared errors in pixels over
#: both offset components across the disk, so the bound scales with the disk.
_FIT_RADIUS = 6
_MAX_FIT_RESIDUAL_PER_PX = 1.5

#: The fitted transform's Jacobian determinant must stay away from zero: a
#: mapping that collapses a neighbourhood to a line or a point fits any offset
#: field and means nothing. Bounded above as well, because a duplication that
#: magnifies by more than this is not a paste, it is a different figure.
_MIN_JACOBIAN_DET = 0.05
_MAX_JACOBIAN_DET = 20.0

#: A matched region must be a real, contiguous area. Smaller than the
#: production engine's 35x35 because the images this engine exists to reach are
#: themselves smaller -- the median BioFors blot positive is 58 px tall, so a
#: 1,225 px floor is a fifth of its height squared.
_MIN_REGION_PX = 20 * 20

#: HOW FAR APART THE TWO REGIONS' CENTRES MUST BE. Distinct from
#: `_MIN_OFFSET_PX`, which bounds the SEARCH; this bounds the ANSWER.
#:
#: The dominant false-positive class on real blots, named by looking at the
#: pictures: a smooth saturated band matching ITSELF along its own length, or
#: matching the visually identical band one lane over. Two windows a short way
#: apart on one band have near-identical descriptors AND a locally constant
#: offset field, so they satisfy the affine verifier honestly. It is the same
#: phenomenon `copy_move.py` raised its own floor to 64 px for ("a smooth image
#: correlates with itself at short shifts no matter what it shows").
#:
#: MEASURED on BioFors IDD Blot/Gel (74 positives, 1,128 searched negatives),
#: as the distance between the two reported region centres:
#:
#:     floor   positives localised   fire rate
#:      0 px        32 (43.2%)         12.8%
#:     40 px        32 (43.2%)          9.1%     <- free: no recall cost
#:     60 px        26 (35.1%)          5.3%
#:     80 px        25 (33.8%)          3.3%
#:
#: 40 px is the point where the curve is flat in recall: it removes 41 of 144
#: fires and loses nothing. Past it, recall falls faster than the fire rate,
#: and under the recall-first policy a miss is never seen while a look-alike
#: is dismissed in seconds. It is an ABSOLUTE floor, so a panel small enough
#: that a genuine clone moves less than 40 px is out of reach here -- stated
#: because that is exactly the coverage the production engine's 64 px floor
#: loses, just less of it.
_MIN_SEPARATION_PX = 40

#: The eroded core a region must keep before its full extent is restored. The
#: fit window rejects everything within its own radius of a boundary, so the
#: accepted mask is smaller than the region by construction.
_MIN_CORE_PX = 60

#: ...and no more than this fraction of the frame, on both members. A "match"
#: covering most of the image is describing the image, not a paste.
_MAX_AREA_FRACTION = 0.25

#: Shape and overlap vetoes, same values and same reasons as the production
#: engine: a thin strip is a title, an axis or a molecular-weight row, and two
#: boxes that mostly overlap are one region found twice.
_MAX_BOX_ASPECT = 4.5
_MAX_BOX_OVERLAP = 0.30

#: The matched region itself must carry texture, and must not be mostly flat
#: rendered fill. Same values and same reasons as the production engine: a
#: featureless patch matches every other featureless patch, and exact rendered
#: edges (a bar, a gridline, a legend swatch) correlate perfectly while being
#: innocent. These were omitted from the first version of this module and the
#: cost was immediate -- on the first 12 BioFors positives it fired on 8 while
#: localising 3, and on 25% of the negatives.
_MIN_REGION_STD = 4.0
_MAX_FLAT_FRACTION = 0.55

#: Whole-image refusals, shared with the production engine's reasoning.
_MIN_IMAGE_STD = 4.0
_MIN_SIDE = 24          # descriptor window plus the fit disk; NOT 64

#: Layout-pitch tolerance, in pixels, for the montage veto.
_PITCH_TOL_PX = 12


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------
def _zernike_orders(order: int) -> list[tuple[int, int]]:
    """(n, m) with 0 <= m <= n and (n - m) even -- the standard Zernike index
    set. Negative m is omitted because |Z_n,-m| == |Z_n,m|."""
    return [(n, m) for n in range(order + 1) for m in range(n + 1)
            if (n - m) % 2 == 0]


@lru_cache(maxsize=4)
def _zernike_bank(diameter: int = _DIAMETER,
                  order: int = _ZM_ORDER) -> np.ndarray:
    """The complex Zernike basis V_nm(rho, theta) = R_nm(rho) * exp(i m theta),
    sampled on a `diameter` grid and masked to the unit disk.

    R_nm(rho) = sum_s (-1)^s (n-s)! / [s! ((n+m)/2 - s)! ((n-m)/2 - s)!]
                * rho^(n - 2s)

    Correlating an image with conj(V_nm) gives that pixel's Zernike moment, and
    |Z_nm| is invariant to rotation of the patch -- which is the whole reason
    for using these rather than raw pixels.
    """
    from math import factorial

    nm = _zernike_orders(order)
    grid = (2.0 * np.arange(diameter) - diameter + 1.0) / diameter
    xx, yy = np.meshgrid(grid, grid)
    rho = np.sqrt(xx ** 2 + yy ** 2)
    theta = np.arctan2(-yy, xx)
    disk = rho <= 1.0
    npx = max(1, int(disk.sum()))

    bank = np.zeros((len(nm), diameter, diameter), np.complex64)
    for k, (n, m) in enumerate(nm):
        radial = np.zeros_like(rho)
        for s in range((n - m) // 2 + 1):
            coef = ((-1.0) ** s * factorial(n - s)
                    / (factorial(s) * factorial((n + m) // 2 - s)
                       * factorial((n - m) // 2 - s)))
            radial += coef * rho ** (n - 2 * s)
        v = disk * radial * np.exp(1j * m * theta)
        bank[k] = (np.sqrt((n + 1.0) / npx) * v).astype(np.complex64)
    return bank


def _feature_field(img: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, int]:
    """|Zernike moment| at every pixel: (H, W, K) float32, plus the border
    margin whose values are contaminated by the convolution's edge padding and
    must not be matched on."""
    from scipy.signal import fftconvolve

    h, w = img.shape
    k = bank.shape[0]
    feat = np.empty((h, w, k), np.float32)
    for i in range(k):
        # Correlation with conj(V): flip the kernel and conjugate it.
        kern = np.conj(bank[i])[::-1, ::-1]
        resp = (fftconvolve(img, kern.real, mode="same")
                + 1j * fftconvolve(img, kern.imag, mode="same"))
        feat[:, :, i] = np.abs(resp).astype(np.float32)
    lo, hi = float(feat.min()), float(feat.max())
    if hi > lo:
        feat = (feat - lo) / (hi - lo)
    return feat, bank.shape[1] // 2 + 1


# ---------------------------------------------------------------------------
# The nearest-neighbour offset field
# ---------------------------------------------------------------------------
def _valid(off: np.ndarray, yy: np.ndarray, xx: np.ndarray,
           h: int, w: int, margin: int, min_dist: int) -> np.ndarray:
    """In bounds, off the contaminated border, and far enough from self."""
    ty = yy + off[..., 0]
    tx = xx + off[..., 1]
    far = (off[..., 0] ** 2 + off[..., 1] ** 2) >= min_dist * min_dist
    return (far & (ty >= margin) & (ty < h - margin)
            & (tx >= margin) & (tx < w - margin))


#: The eight dihedral views searched for a match. A copy that was ROTATED or
#: MIRRORED before being pasted is not a translation in the original frame, and
#: PatchMatch propagation -- which carries a neighbour's offset unchanged --
#: can only track a field that is locally constant. In the ROTATED frame the
#: same copy IS a translation, so searching the image against each dihedral
#: view of itself turns the hard case back into the easy one.
#:
#: This costs no extra descriptor work. Because |Z_nm| is exactly equivariant
#: (see `_DIAMETER`), the feature field of the rotated image IS the rotated
#: feature field, so each view is an array view, not a recomputation.
#:
#: MEASURED on the planted fixtures: with `identity` alone a 90-degree rotated
#: paste is found at 0.3% of its pixels and a mirrored one at 0%, while the
#: verifier handed the true field accepts 100% of the same region -- the miss
#: was entirely in the search.
_DIHEDRAL = ("identity", "rot90", "rot180", "rot270",
             "mirror", "mirror_rot90", "mirror_rot180", "mirror_rot270")


def _view(a: np.ndarray, name: str) -> np.ndarray:
    """One dihedral view of an array, spatially (axes 0 and 1)."""
    if name.startswith("mirror"):
        a = a[:, ::-1]
        name = name[len("mirror"):].lstrip("_") or "identity"
    return {"identity": lambda x: x,
            "rot90": lambda x: np.rot90(x, 1, (0, 1)),
            "rot180": lambda x: np.rot90(x, 2, (0, 1)),
            "rot270": lambda x: np.rot90(x, 3, (0, 1))}[name](a)


#: Descriptor quantisation used to SEED the search, and how many partners each
#: pixel is offered from its own bin.
_SEED_LEVELS = 96
_SEED_PARTNERS = 2


#: Fixed 64-bit mixing vector for the seed hash. Deterministic: the same panel
#: must produce the same candidates on every run, or two sweeps of one corpus
#: disagree for no reason a reader could check.
_SEED_MIX = np.array([0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F,
                      0x165667B1, 0x9E3779B9, 0x7FEB352D, 0x846CA68B,
                      0xFF51AFD7, 0xC4CEB9FE, 0xD6E8FEB8, 0xA5A5A5A5],
                     dtype=np.int64)


def _hash_keys(feat: np.ndarray, phase: float) -> np.ndarray:
    """One 64-bit key per pixel from its QUANTISED descriptor.

    Collisions are harmless -- a colliding pixel is merely offered as a
    candidate and loses on its actual descriptor distance -- so a cheap mixing
    hash is enough and no exact grouping is needed.
    """
    k = feat.shape[-1]
    q = np.floor(feat.reshape(-1, k) * _SEED_LEVELS + phase).astype(np.int64)
    return (q * _SEED_MIX[:k]).sum(1)


def _hash_candidates(feat: np.ndarray, gfeat: np.ndarray):
    """Positions in the view whose descriptor quantises like each pixel's.

    Random initialisation is what PatchMatch normally starts from, and for this
    problem it is far too sparse. A pasted region of 1,800 px in a 144,000 px
    panel gets its partner into the initial draw with probability of about 1%,
    so a small clone is never seeded and propagation has nothing to spread.
    MEASURED: a 60x30 paste moved 40 px had ZERO pixels holding the true
    offset, while the verifier accepts that same region outright once handed
    it -- the miss was entirely in the seeding.

    A copy is near-exact, so its descriptor is near-identical, so quantising
    and grouping finds it directly. This is the lexicographic step of classical
    block matching, used only to SEED a field that PatchMatch then grows and
    refines. Bins are offered at two phases half a bin apart so a pair that
    straddles a bin boundary is not lost to the quantisation itself.

    Yields (row, col) arrays shaped like `feat`'s first two axes.
    """
    gh, gw, _ = gfeat.shape
    h, w, _ = feat.shape
    for phase in (0.0, 0.5):
        gkeys = _hash_keys(gfeat, phase)
        order = np.argsort(gkeys, kind="stable")
        srt = gkeys[order]
        keys = _hash_keys(feat, phase)
        lo = np.searchsorted(srt, keys, "left")
        hi = np.searchsorted(srt, keys, "right")
        size = hi - lo
        has = size > 0
        for step in range(_SEED_PARTNERS):
            pick = np.zeros(keys.size, np.int64)
            pick[has] = order[lo[has] + (step % size[has])]
            yield (np.where(has, pick // gw, 0).astype(np.int32).reshape(h, w),
                   np.where(has, pick % gw, 0).astype(np.int32).reshape(h, w))


def _match_field(feat, gfeat, gy, gx, margin, min_dist, rng, restarts=3, valid=None, gvalid=None):
    """Nearest-neighbour field from `feat` into one dihedral view `gfeat`.

    PatchMatch (Barnes et al., SIGGRAPH 2009): random initialisation, then
    alternating propagation and random search. Propagation is done by JUMP
    FLOODING rather than a sequential scan -- the sequential version is what
    makes the published algorithm fast and cannot be vectorised, while halving
    the jump distance each pass gives the same reach, a match found anywhere
    crossing the image in log2(side) passes.

    `gy`/`gx` map a position in the view back to ORIGINAL-frame coordinates, so
    the minimum-separation rule and the border exclusion are always applied
    where they mean something: to the two regions of the actual image.

    Returns the offset field in the ORIGINAL frame and its per-pixel distance.
    """
    h, w, _ = feat.shape
    gh, gw, _ = gfeat.shape
    flat = np.ascontiguousarray(feat.reshape(h * w, feat.shape[2]))
    gflat = np.ascontiguousarray(gfeat.reshape(gh * gw, gfeat.shape[2]))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    self_flat = flat[(yy * w + xx).ravel()].reshape(h, w, -1)

    def resolve(sy, sx):
        """View coordinates -> original-frame offsets, plus validity."""
        cy = np.clip(sy, 0, gh - 1)
        cx = np.clip(sx, 0, gw - 1)
        oy, ox = gy[cy, cx], gx[cy, cx]
        off = np.stack([oy - yy, ox - xx], -1).astype(np.int32)
        ok = ((sy == cy) & (sx == cx)
              & ((off[..., 0] ** 2 + off[..., 1] ** 2) >= min_dist * min_dist)
              & (oy >= margin) & (oy < h - margin)
              & (ox >= margin) & (ox < w - margin))
        if valid is not None:
            ok &= valid
        if gvalid is not None:
            ok &= gvalid[cy, cx]
        return off, ok, cy, cx

    def score(sy, sx):
        off, ok, cy, cx = resolve(sy, sx)
        d = gflat[(cy * gw + cx).ravel()].reshape(h, w, -1) - self_flat
        return np.where(ok, np.einsum("ijk,ijk->ij", d, d), np.inf), off

    sy = np.zeros((h, w), np.int32)
    sx = np.zeros((h, w), np.int32)
    best = np.full((h, w), np.inf, np.float32)
    # Several random restarts: one uniform draw leaves large areas with no
    # plausible starting match, and jump flooding can only spread what exists.
    for _ in range(restarts):
        cy = rng.integers(0, gh, size=(h, w)).astype(np.int32)
        cx = rng.integers(0, gw, size=(h, w)).astype(np.int32)
        sc, _off = score(cy, cx)
        t = sc < best
        sy[t], sx[t], best[t] = cy[t], cx[t], sc[t].astype(np.float32)

    def offer(cy, cx):
        nonlocal sy, sx, best
        sc, _off = score(cy, cx)
        t = sc < best
        sy[t], sx[t], best[t] = cy[t], cx[t], sc[t].astype(np.float32)

    # Seeds from the descriptor hash. Without these a small pasted region is
    # never proposed at all and propagation has nothing to spread (see
    # `_hash_candidates`); they are offered before the jump flood so it can
    # grow them.
    for cy, cx in _hash_candidates(feat, gfeat):
        offer(cy, cx)

    step = 1 << int(np.ceil(np.log2(max(2, max(h, w)))))
    while step >= 1:
        for dy, dx in ((-step, 0), (step, 0), (0, -step), (0, step)):
            # A neighbour's match, moved by the same displacement: the
            # candidate this pixel would have if both belong to one pasted
            # region. In the right dihedral view that holds for a rotated or
            # mirrored paste too, which is the point of searching the views.
            # np.roll(s, d)[p] is the neighbour at p - d, so the candidate
            # this pixel inherits is that neighbour's match moved by +d. The
            # opposite sign silently encodes a 180-degree rotation instead: it
            # made the `rot180` view "find" plain translations while `identity`
            # found nothing at all, which is how it was caught.
            offer(np.roll(sy, (dy, dx), (0, 1)) + dy,
                  np.roll(sx, (dy, dx), (0, 1)) + dx)
        for _ in range(_PM_RANDOM_CANDIDATES):
            r = max(1, step)
            offer((sy + rng.integers(-r, r + 1, (h, w))).astype(np.int32),
                  (sx + rng.integers(-r, r + 1, (h, w))).astype(np.int32))
        step //= 2

    off, ok, _cy, _cx = resolve(sy, sx)
    return off, np.where(ok, best, np.inf)


def _offset_fields(feat, margin, min_dist, rng, transforms=_DIHEDRAL, valid=None):
    """One offset field PER dihedral view, not one field merged across them.

    Merging per pixel was tried first and is wrong: a wrong view wins a few
    pixels of a genuine region by chance and punches holes in it, and the
    affine fit -- which needs a COHERENT neighbourhood -- then sees confetti.
    MEASURED: merging lost a planted paste in a 58 px strip that the identity
    view alone had found. Each view keeps its own field, and the candidates
    they produce compete at the end, where a whole region is compared with a
    whole region rather than a pixel with a pixel.
    """
    h, w, _ = feat.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    for name in transforms:
        gy = _view(yy, name).astype(np.int32)
        gx = _view(xx, name).astype(np.int32)
        off, dist = _match_field(feat, _view(feat, name), gy, gx,
                                 margin, min_dist, rng, valid=valid,
                                 gvalid=None if valid is None else _view(valid, name))
        yield name, off, dist


def _regularise(off: np.ndarray, radius: int = _REGULARISE_RADIUS) -> np.ndarray:
    """Median-filter the offset field. A genuine region's offsets are locally
    constant, so the median leaves them alone and deletes isolated wrong
    matches; filtering the ABSOLUTE match coordinates instead would blur a real
    region's edge, because those vary across the image by construction."""
    from scipy.ndimage import median_filter
    size = 2 * radius + 1
    return np.stack([median_filter(off[..., 0], size=size, mode="nearest"),
                     median_filter(off[..., 1], size=size, mode="nearest")],
                    -1).astype(np.int32)


# ---------------------------------------------------------------------------
# The verifier: is the offset field locally AFFINE?
# ---------------------------------------------------------------------------
def _disk(radius: int) -> np.ndarray:
    """A disk structuring element. Used for morphology, not for the fit -- the
    fit window is square so its kernels stay separable."""
    u, v = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return u * u + v * v <= radius * radius


@lru_cache(maxsize=4)
def _fit_kernels(radius: int):
    """The pieces of a local least-squares affine fit over a SQUARE window.

    Fitting `y(p + d) ~ c0*d_row + c1*d_col + c2` at every pixel looks like a
    per-pixel solve, but the design matrix is the SAME window everywhere, so
    the normal equations reduce to three correlations and one fixed 3x3
    inverse:

        b_k = sum_d X[d, k] * y(p + d)     -> correlate(y, kernel_k)
        c   = G^-1 b,  G = X^T X           -> arithmetic, no convolution
        residual = sum_d y^2 - c . b       -> one more correlation, of y^2

    A square window rather than a disk because all four kernels are then
    SEPARABLE -- [d_row] x [1], [1] x [d_col], [1] x [1] -- so each is two
    1-D passes instead of one 2-D one. The fit runs once per dihedral view, so
    this is the difference between a second per panel and eight.
    """
    r = np.arange(-radius, radius + 1, dtype=np.float64)
    one = np.ones_like(r)
    u = np.repeat(r[:, None], r.size, 1)
    v = np.repeat(r[None, :], r.size, 0)
    x = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1)
    g_inv = np.linalg.inv(x.T @ x)
    # (row kernel, column kernel) for each of the three design columns.
    seps = ((r, one), (one, r), (one, one))
    return seps, g_inv, float(u.size)


def _sep_correlate(field: np.ndarray, row_k, col_k) -> np.ndarray:
    from scipy.ndimage import correlate1d
    out = correlate1d(field, row_k, axis=0, mode="nearest")
    return correlate1d(out, col_k, axis=1, mode="nearest")


def _local_affine(off: np.ndarray, radius: int = _FIT_RADIUS):
    """Per-pixel local affine fit of the MATCH field.

    THIS IS THE VERIFIER, and it is the part the production engine does not
    have. That engine asks whether two regions correlate; this asks whether the
    field of offsets is locally affine, which a genuine copied region satisfies
    by construction and coincidental matches do not. MEASURED on a planted
    90-degree rotation: handed the true field it accepts 100% of the region's
    interior at residual 0.000/px and |det| 1.000, while the same region's mean
    residual under a wrong field is 4,009/px.

    Returns the summed squared residual over the window (both components), the
    determinant of the fitted mapping's Jacobian, and the Jacobian itself. A
    pure translation has det == 1; a mapping that collapses a neighbourhood to
    a line has det == 0 and fits any offsets at all, which is why it is refused
    rather than trusted.
    """
    h, w, _ = off.shape
    yy, xx = np.mgrid[0:h, 0:w]
    seps, g_inv, _npx = _fit_kernels(radius)

    jac = np.empty((h, w, 2, 2))
    residual = np.zeros((h, w))
    for i, field in enumerate((yy + off[..., 0], xx + off[..., 1])):
        field = field.astype(np.float64)
        b = np.stack([_sep_correlate(field, rk, ck) for rk, ck in seps], -1)
        c = b @ g_inv.T                       # (H, W, 3)
        residual += (_sep_correlate(field * field, *seps[2])
                     - np.einsum("ijk,ijk->ij", c, b))
        jac[..., i, 0] = c[..., 0]            # d(field)/d(row)
        jac[..., i, 1] = c[..., 1]            # d(field)/d(col)
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    # Least squares cannot produce a negative residual; only rounding can.
    return np.maximum(residual, 0.0), det, jac


def _transform_of(jac: np.ndarray) -> dict:
    """Scale, rotation and reflection of a mean Jacobian, via its SVD.

    This is what the production engine cannot report at all: it tests
    translations, so a rotated or mirrored paste has no representation in its
    output, let alone a wrong one.
    """
    u, s, vt = np.linalg.svd(jac)
    rot = u @ vt
    flip = float(np.sign(np.linalg.det(rot)))
    if flip < 0:                               # factor the reflection out
        rot = rot @ np.array([[flip, 0.0], [0.0, 1.0]])
    angle = float(np.degrees(np.arctan2(rot[1, 0] - rot[0, 1],
                                        rot[0, 0] + rot[1, 1])))
    return {"scale": round(float(np.mean(s)), 3),
            "rotation_deg": round(angle, 1),
            "flip": flip < 0}


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------
def _restore_extent(sel: np.ndarray, off: np.ndarray, jac: np.ndarray,
                    radius: int = _FIT_RADIUS):
    """Give a matched region back the border the fit window ate, and map it
    through the recovered transform to find its partner.

    A pixel within `radius` of the region's edge is rejected only because its
    fit window straddles the boundary, so the accepted mask is an EROSION of
    the real region -- measured at 37% of a planted paste's true area, which
    pushed genuine small clones under the minimum-area floor. Dilating by the
    fit radius restores it; the published method does the same thing for the
    same reason.

    The partner is found by pushing the restored region through the region's
    MEAN AFFINE MAP rather than by adding a translation, because for a rotated
    or mirrored match a translation is the wrong shape and would put the second
    box in the wrong place.
    """
    from scipy.ndimage import binary_dilation, binary_fill_holes

    grown = binary_fill_holes(binary_dilation(sel, _disk(radius)))
    ys, xs = np.nonzero(sel)
    a = jac[sel].mean(axis=0)                       # 2x2, rows are (ty, tx)
    p0 = np.array([ys.mean(), xs.mean()])
    t0 = np.array([(ys + off[sel][:, 0]).mean(), (xs + off[sel][:, 1]).mean()])
    gy, gx = np.nonzero(grown)
    rel = np.stack([gy - p0[0], gx - p0[1]], -1)
    tgt = rel @ a.T + t0
    return grown, _bbox(gy, gx), _bbox(tgt[:, 0], tgt[:, 1]), a


def _bbox(ys, xs) -> list[int]:
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _aspect(box) -> float:
    wd, ht = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    return max(wd, ht) / min(wd, ht)


def _overlap_frac(a, b) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if iw * ih == 0:
        return 0.0
    return (iw * ih) / max(1, min((a[2] - a[0]) * (a[3] - a[1]),
                                  (b[2] - b[0]) * (b[3] - b[1])))


def _area(box) -> int:
    return max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _region_ncc(img: np.ndarray, box, dy: int, dx: int) -> float:
    """Correlation of the two regions after aligning them by the recovered
    translation. REPORTED, NOT GATED -- the whole reason this engine exists is
    that mean NCC was measured to confirm only 27% of real duplications when
    handed the true offset. It stays in the payload because a reviewer and the
    overlay adjudicator both read it, and a field that is always absent is
    worse than one that is honest about what it is."""
    h, w = img.shape
    y0, y1 = max(0, box[1]), min(h, box[3] + 1)
    x0, x1 = max(0, box[0]), min(w, box[2] + 1)
    sy0, sy1, sx0, sx1 = y0 + dy, y1 + dy, x0 + dx, x1 + dx
    if not (0 <= sy0 and sy1 <= h and 0 <= sx0 and sx1 <= w):
        return 0.0
    p = img[y0:y1, x0:x1].astype(np.float64).ravel()
    q = img[sy0:sy1, sx0:sx1].astype(np.float64).ravel()
    if p.size < 16 or q.size != p.size or p.std() < 1e-6 or q.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(p, q)[0, 1])


def _panel_pitches(gray: np.ndarray) -> tuple[list, bool]:
    """Pairwise distances between the origins of this figure's own sub-panels.

    Same idea and same tolerance as the production engine: a repeat at the
    panel pitch is the figure's layout, not a paste. Unlike that engine the
    pitch here is applied PER CANDIDATE PAIR, because a dense field recovers a
    different translation for each region rather than one for the image.
    """
    try:
        from .panels import segment_gray
        seg = segment_gray(gray)
    except Exception:
        # Unknown layout is UNCERTAIN, never "this figure has no panels": the
        # pitch veto silently stops guarding if a failure reads as "no pitches".
        return [], True
    boxes = list(seg.get("boxes") or [])
    origins = [(b[0], b[1]) for b in boxes]
    pitches = []
    for i in range(len(origins)):
        for j in range(i + 1, len(origins)):
            dy = abs(origins[i][0] - origins[j][0])
            dx = abs(origins[i][1] - origins[j][1])
            if dy + dx > 0:
                pitches.append((dy, dx))
    return pitches, bool(seg.get("segmentation_uncertain"))


def _miss(reason: str, kind=None, uncertain: bool = False,
          searched: bool = False) -> dict[str, Any]:
    """A refusal that SAYS WHY. Never an empty result with an empty reason:
    absence read as evidence is the defect this whole toolkit exists to catch,
    and `tests/test_copy_move.py::test_every_refusal_says_why` pins it for the
    production engine."""
    assert reason, "a refusal without a reason is an absence presented as a result"
    return {"found": False, "reason": reason, "engine": "dense",
            "searched": searched, "offset": None, "area_px": 0, "regions": [],
            "mean_ncc": None, "flat_fraction": None, "region_std": None,
            "transform": None, "scale_searched": None, "sub_panel": None,
            "panel_kind": kind, "segmentation_uncertain": uncertain}


def detect_copy_move_dense(gray: np.ndarray, *,
                           min_offset_px: int = _MIN_OFFSET_PX,
                           max_side: int = _MAX_SIDE,
                           transforms: tuple = _DIHEDRAL,
                           seed: int = _PM_SEED, valid=None) -> dict[str, Any]:
    """Is a region of this panel a copy of another region of the same panel?

    Same result contract as `copy_move.detect_copy_move`, so every downstream
    consumer -- `image_analysis._tier5_region_gate`, `copy_move.render_overlay`,
    `screening_visuals._clone_regions`, `review_media._write_clone_overlay` --
    works unchanged. Adds `engine`, `searched` and `transform`.

    `offset` stays the pair's integer translation even when a rotation or a
    scale was recovered, because the overlay renderer and the `periodic_scaffold`
    gate both read it as one; `transform` is where the rest of the recovered
    mapping is reported, and `transform["is_translation"]` says whether `offset`
    describes the match on its own.
    """
    from .text_regions import require_spatial_eligibility
    require_spatial_eligibility('clones', valid)
    if gray is None or getattr(gray, "ndim", 0) != 2:
        return _miss("not a 2-D grayscale image")
    if min(gray.shape) < _MIN_SIDE:
        return _miss(f"image too small to search: the shorter side is "
                     f"{min(gray.shape)} px and the descriptor window plus its "
                     f"fit disk needs {_MIN_SIDE}")

    kind = classify_panel_kind(gray, valid=valid)
    if not kind.get("searchable", True):
        return _miss(kind["reason"], kind=kind)

    pitches, uncertain = _panel_pitches(gray)
    img, scale = _downscale(gray) if max(gray.shape) > max_side else (
        gray.astype(np.float64), 1.0)
    if img.std() < _MIN_IMAGE_STD:
        return _miss("the image is too flat to search: a uniform field "
                     "matches itself everywhere and means nothing", kind=kind,
                     uncertain=uncertain)
    pitches = [(py * scale, px * scale) for py, px in pitches]

    from scipy.ndimage import gaussian_filter, label, sum_labels

    hi = img - gaussian_filter(img, _HIPASS_SIGMA)
    feat, margin = _feature_field(hi.astype(np.float32), _zernike_bank())
    from .sample_validity import resize_valid, neighborhood
    allowed = resize_valid(valid, img.shape)
    clean = neighborhood(allowed, margin+int(np.ceil(4*_HIPASS_SIGMA)))
    from .eligibility_audit import grid
    grid('legacy_dense_clone_centers', clean, {'radius':margin+int(np.ceil(4*_HIPASS_SIGMA)),'units':'grid pixels'})
    if clean is not None and int(clean.sum()) < _MIN_REGION_PX:
        result = _miss('insufficient nontext descriptor support', kind=kind)
        result.update(complete=False, status='incomplete')
        return result
    min_dist = max(min_offset_px, _DIAMETER)
    h, w = img.shape
    if h - 2 * margin < 2 * _FIT_RADIUS or w - 2 * margin < 2 * _FIT_RADIUS:
        return _miss("image too small once the descriptor border is excluded",
                     kind=kind, uncertain=uncertain)

    rng = np.random.default_rng(seed)
    _seps, _g_inv, npx = _fit_kernels(_FIT_RADIUS)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    frame = float(img.size)
    inv = 1.0 / scale if scale else 1.0

    best = None
    rejected: list[str] = []
    searched_any = False
    for view, raw, _dist in _offset_fields(feat, margin, min_dist, rng,
                                           transforms, valid=clean):
        searched_any = True
        off = _regularise(raw)
        residual, det, jac = _local_affine(off)
        keep = (
            (residual <= _MAX_FIT_RESIDUAL_PER_PX * npx)
            & (np.abs(det) >= _MIN_JACOBIAN_DET)
            & (np.abs(det) <= _MAX_JACOBIAN_DET)
            & _valid(off, yy, xx, h, w, margin, min_dist)
        )
        if clean is not None:
            keep &= neighborhood(np.isfinite(_dist), _FIT_RADIUS+_REGULARISE_RADIUS)
        lab, n = label(keep, np.ones((3, 3)))
        if not n:
            continue
        sizes = sum_labels(keep, lab, index=np.arange(1, n + 1))
        for i in np.argsort(sizes)[::-1]:
            # A small CORE is only a reason to stop looking; the area that
            # decides is the restored extent below. Testing the eroded core
            # against the area floor rejected a planted 42x42 paste whose core
            # was 349 px and whose real region is 1,764.
            if sizes[i] < _MIN_CORE_PX:
                break
            sel = lab == i + 1
            grown, src, cpy, amean = _restore_extent(sel, off, jac)
            if clean is not None:
                # Region restoration cannot read pixels excluded from the field.
                grown &= clean
                target_y = yy + off[:, :, 0].astype(np.int32)
                target_x = xx + off[:, :, 1].astype(np.int32)
                inside = (target_y >= 0) & (target_y < h) & (target_x >= 0) & (target_x < w)
                target_clean = np.zeros_like(clean)
                target_clean[inside] = clean[target_y[inside], target_x[inside]]
                grown &= target_clean
            dy = int(np.median(off[sel][:, 0]))
            dx = int(np.median(off[sel][:, 1]))
            area_px = int(grown.sum())
            if area_px < _MIN_REGION_PX * scale * scale:
                continue
            if _is_layout_pitch(dy, dx, pitches):
                rejected.append("the offset is the figure's own panel pitch")
                continue
            if (_area(src) > _MAX_AREA_FRACTION * frame
                    or _area(cpy) > _MAX_AREA_FRACTION * frame):
                rejected.append("the region covers too much of the frame")
                continue
            if _aspect(src) >= _MAX_BOX_ASPECT or _aspect(cpy) >= _MAX_BOX_ASPECT:
                rejected.append("the region is a thin strip")
                continue
            if _overlap_frac(src, cpy) > _MAX_BOX_OVERLAP:
                rejected.append("the two regions are mostly the same pixels")
                continue
            sep = float(np.hypot((src[0] + src[2]) / 2 - (cpy[0] + cpy[2]) / 2,
                                 (src[1] + src[3]) / 2 - (cpy[1] + cpy[3]) / 2))
            if sep < _MIN_SEPARATION_PX * scale:
                rejected.append(
                    f"the two regions are only {sep:.0f} px apart; a smooth "
                    f"band matches itself along its own length")
                continue
            if float(img[grown].std()) < _MIN_REGION_STD:
                rejected.append("the repeated region carries almost no texture")
                continue
            if float(_flat_fraction(img, grown)) > _MAX_FLAT_FRACTION:
                rejected.append("the repeated region is flat rendered artwork")
                continue
            cand = (area_px, view, grown, src, cpy, dy, dx, amean)
            # Across views a WHOLE region competes with a whole region. The
            # per-pixel merge this replaced let a wrong view punch holes in a
            # genuine one, which the affine fit then could not read.
            if best is None or cand[0] > best[0]:
                best = cand
            break

    if not searched_any:
        return _miss("no dihedral view was searched", kind=kind,
                     uncertain=uncertain)
    if best is None:
        why = rejected[0] if rejected else (
            "no region's offsets fit a single local transform")
        return _miss(f"searched, and refused: {why}", kind=kind,
                     uncertain=uncertain, searched=True)

    area, view, sel, src, cpy, dy, dx, amean = best
    transform = _transform_of(amean)
    transform["is_translation"] = (abs(transform["scale"] - 1.0) < 0.05
                                   and abs(transform["rotation_deg"]) < 3.0
                                   and not transform["flip"])
    ncc = _region_ncc(img, src, dy, dx) if transform["is_translation"] and valid is None else None
    region_std = float(img[sel].std())
    flat = float(_flat_fraction(img, sel))

    src_o = [int(round(v * inv)) for v in src]
    cpy_o = [int(round(v * inv)) for v in cpy]
    dxo, dyo = int(round(dx * inv)), int(round(dy * inv))
    move = "a translation" if transform["is_translation"] else (
        f"scale {transform['scale']:.2f}, rotation {transform['rotation_deg']:.0f} deg"
        + (", mirrored" if transform["flip"] else ""))
    return {
        "found": True, "reason": "", "engine": "dense", "searched": True,
        "duplication_evidence": True, "kind": "copy_move",
        "offset": [dxo, dyo], "area_px": int(round(area * inv * inv)),
        "regions": [{"role": "source", "bbox": src_o},
                    {"role": "copy", "bbox": cpy_o}],
        "mean_ncc": None if ncc is None else round(ncc, 3),
        "flat_fraction": round(float(flat), 3),
        "region_std": round(region_std * 1.0, 2),
        "transform": transform,
        "scale_searched": round(scale, 3), "sub_panel": None,
        "view": view,
        "panel_kind": kind, "segmentation_uncertain": uncertain,
        # The direction is NOT recovered: a copy-move detector sees two regions
        # that agree, not which one came first. The roles are a stable display
        # label, and saying so here stops a reader treating "source" as a claim.
        "direction_determined": False,
        "sentence": (
            f"A region of this panel at {src_o} matches another at {cpy_o} "
            f"under {move}; {int(round(area * inv * inv))} px agree on one "
            f"local transform."),
    }
