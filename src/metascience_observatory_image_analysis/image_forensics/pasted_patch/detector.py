"""Find rectangles inside one panel whose pixel noise differs from the panel's.

WHAT IT LOOKS FOR. Eraser, fill, a smudged cover-up, or a rectangle pasted in
from a cleaner or noisier source all leave the same trace: a compact,
straight-sided region whose fine-scale noise differs from the background
around it. JPEG does not remove that difference. It quantises a flat fill to
*near*-flat (which is why `_tier5_region_gate` needs a +/-4 tolerance), so
this module never tests for exactly constant pixels. It compares each block's
noise with the panel's own median block noise. The panel is its own control,
as in `blots.seams`, so no corpus-wide calibration is involved.

HOW.
  1. Residual: a 4-neighbour Laplacian, which removes smooth intensity and
     keeps sensor, film and scan grain.
  2. Block noise: the median absolute residual of each 8x8 block (the JPEG
     block size), scaled to a standard deviation. A block that is more than
     half text-masked is left out (NaN).
  3. Background noise: the median block noise over unclipped, measured
     blocks. If it is below `NOISE_FLOOR`, the panel is refused: rendered art
     or an already-flat background holds nothing to compare against.
  4. Candidates: 4-connected components of blocks whose noise is at most
     `QUIET_RATIO` times the background ("quiet": erased, filled, smudged),
     split wherever neighbouring blocks differ in brightness by more than
     `LEVEL_STEP`. Without the split, an erased rectangle beside a white
     margin merges with it and stops being rectangular, which on the first
     dev run was the commonest miss on clearly visible erasures.
     The "loud" side (noise at least `1 / QUIET_RATIO` times the
     background, for a paste from a noisier source) is available but off by
     default. MEASURED on the dev split's first run: 13 of 372 clean panels
     fired on it, almost all on blot band edges, and it recovered 0-2 edits
     per cell. Biological content is loud.
  4b. Peers: quiet is only suspicious against blocks of the SAME brightness.
     JPEG zeroes every AC coefficient of a block whose noise is below the
     quantiser step, so dim fluorescence backgrounds, white lumens and pale
     blot membranes come out of a publisher as runs of EXACTLY flat 8x8
     blocks. MEASURED on the dev split's second run: 9 of the 11 clean-panel
     fires had noise 0.0, with hundreds of same-brightness peers whose
     MEDIAN noise was higher, so a median comparison could not see it. What
     separates them is how COMMON quiet is at that brightness: the candidate
     is refused (`quiet_like_peers`) when more than `PEER_QUIET_MAX` of the
     blocks within `PEER_LEVEL` grey levels elsewhere in the panel are quiet
     as well. An eraser in a noisy background has noisy peers.
  5. Gates, each reported by name when it refuses a candidate:
       touches_border   within one block of the panel edge (the crop cut,
                        gutters and margins are straight and flat by
                        construction)
       too_small        fewer than `MIN_BLOCKS` blocks or `MIN_AREA_FRAC`
       too_large        over `MAX_AREA_FRAC` of the panel
       thin             a bounding-box side under `MIN_SIDE_BLOCKS` blocks
                        (lines, rules, gutters)
       not_rectangular  component fill of its bounding box < `MIN_FILL`
       quiet_like_peers over `PEER_QUIET_MAX` of its brightness peers are
                        quiet too (JPEG flattening, clipping)
       clipped          mostly saturated pixels, in a panel with as much
                        saturation elsewhere (overexposure, not an edit)

NOTHING HERE IS A VERDICT. `found` means "a candidate passed the gates". The
constants are declared starting values, and the benchmark (`bench.py`)
measures them against the null of screened-clean panels and against
synthetic injections. Read its record before changing them or wiring a
consumer.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

#: The JPEG transform block. Not a tunable.
BLOCK = 8
#: Step between noise windows. Each window is still BLOCK x BLOCK (the noise
#: estimate keeps its 64 samples); a step under BLOCK overlaps them, so a
#: region's edges are placed to within STRIDE px instead of BLOCK px. Counts
#: below that are "in blocks" are converted to windows by `_cells`.
STRIDE = 8
#: A panel needs this many pixels on its short side.
MIN_SIDE = 48
#: Background residual sigma (grey levels) below which there is no noise to
#: compare against.
NOISE_FLOOR = 0.5
#: A quiet block's noise is at most this fraction of the background's; a
#: loud block's is at least its inverse.
QUIET_RATIO = 0.25
MIN_BLOCKS = 6
MIN_SIDE_BLOCKS = 2
MIN_AREA_FRAC = 0.005
MAX_AREA_FRAC = 0.5
MIN_FILL = 0.8
#: Neighbouring quiet blocks join one candidate only within this many grey
#: levels of each other (block medians).
LEVEL_STEP = 6
#: Brightness peers: other blocks within this many grey levels.
PEER_LEVEL = 12
#: A quiet candidate is refused when more than this share of its brightness
#: peers are quiet too (see 4b).
PEER_QUIET_MAX = 0.10
#: Grey levels counted as saturated.
CLIP_LO, CLIP_HI = 1, 254
#: A quiet region whose median grey is within this many levels of black or
#: white is refused as "near_clipped": a saturated blot band or highlight that
#: JPEG has flattened short of the `CLIP_LO`/`CLIP_HI` test. 8 was tuned on
#: the internal dev half; 4 (2026-11-23) keeps every headline null cell of both dev
#: halves identical (2 extra fires in 0.5-0.75x q95 cells, empty dark field),
#: raises erase recall at q85 (internal 40.7 -> 42.0%, Berrio 48.9 -> 51.3%), and
#: on RSIID removed nuclei 43 -> 137 of 412 with no unedited twin firing --
#: a fill of dark fluorescence background sits at grey 4-8. 0 adds fires.
NEAR_CLIP = 4
#: Extra, stricter quiet thresholds (times the background) searched after
#: `QUIET_RATIO`. An erasure in a sparse dark field merges with the faintly
#: grainy field beside it at `QUIET_RATIO` and fails `MIN_FILL`; its flat
#: core separates at a lower ratio. The peer test keeps `QUIET_RATIO`.
#: Measured on the dev halves: erase recall at q85 +4 pts on internal, +6 on
#: Berrio, clean-panel fires unchanged; adding 0.04 added nothing.
CORE_RATIOS: tuple = (0.1,)
#: Candidates returned per panel, best first.
TOP_N = 5

_MAD_TO_SIGMA = 1.4826


def _as_gray(gray) -> np.ndarray:
    a = np.asarray(gray)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return a.astype(np.float32)


def _blocks(a: np.ndarray) -> np.ndarray:
    """(H, W) -> (hb, wb, BLOCK*BLOCK): BLOCK x BLOCK windows every STRIDE px."""
    if STRIDE == BLOCK:
        hb, wb = a.shape[0] // BLOCK, a.shape[1] // BLOCK
        a = a[:hb * BLOCK, :wb * BLOCK]
        return a.reshape(hb, BLOCK, wb, BLOCK).swapaxes(1, 2).reshape(hb, wb, BLOCK * BLOCK)
    win = np.lib.stride_tricks.sliding_window_view(a, (BLOCK, BLOCK))[::STRIDE, ::STRIDE]
    return win.reshape(win.shape[0], win.shape[1], BLOCK * BLOCK)


def _cells(n_blocks: float, dim: int = 2) -> int:
    """A count stated in BLOCK units, in windows (per side when dim=1)."""
    return int(round(n_blocks * (BLOCK / STRIDE) ** dim))


def cell_box(box) -> tuple[slice, slice]:
    """(rows, cols) of the windows lying wholly inside pixel box [x0,y0,x1,y1]."""
    x0, y0, x1, y1 = box
    first = lambda v: -(-v // STRIDE)  # noqa: E731
    last = lambda v: (v - BLOCK) // STRIDE + 1  # noqa: E731
    return slice(first(y0), max(first(y0), last(y1))), slice(first(x0), max(first(x0), last(x1)))


def noise_map(gray, valid=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-block residual sigma, clipped fraction and median grey level.

    A block's noise is NaN when more than half of it is masked out by `valid`."""
    g = _as_gray(gray)
    res = ndimage.laplace(g) / np.sqrt(20.0)  # unit gain on white noise
    noise = np.median(_blocks(np.abs(res)), axis=-1) * _MAD_TO_SIGMA
    gb = _blocks(g)
    clipped = ((gb <= CLIP_LO) | (gb >= CLIP_HI)).mean(axis=-1)
    level = np.median(gb, axis=-1)
    if valid is not None:
        v = _blocks(np.asarray(valid, dtype=np.float32)).mean(axis=-1)
        noise = np.where(v >= 0.5, noise, np.nan)
    return noise, clipped, level


def _components(mask: np.ndarray, level: Optional[np.ndarray]) -> list[np.ndarray]:
    """4-connected components of `mask`, cut where neighbouring levels differ
    by more than `LEVEL_STEP` (no cut when `level` is None: a noisy paste's
    block medians vary by construction)."""
    if level is None:
        lab, k = ndimage.label(mask)
        return [c for c in (lab == i for i in range(1, k + 1)) if c.sum() >= 2]
    hb, wb = mask.shape
    idx = np.arange(hb * wb).reshape(hb, wb)
    rows, cols = [], []
    for a, b, la, lb in ((mask[:, :-1], mask[:, 1:], level[:, :-1], level[:, 1:]),
                         (mask[:-1, :], mask[1:, :], level[:-1, :], level[1:, :])):
        ok = a & b & (np.abs(la - lb) <= LEVEL_STEP)
        ia = idx[:, :-1] if a.shape[1] == wb - 1 else idx[:-1, :]
        ib = idx[:, 1:] if a.shape[1] == wb - 1 else idx[1:, :]
        rows.append(ia[ok])
        cols.append(ib[ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(r.size, np.int8), (r, c)), shape=(hb * wb, hb * wb))
    _, lab = connected_components(graph, directed=False)
    lab = lab.reshape(hb, wb)
    out = []
    for value in np.unique(lab[mask]):
        comp = mask & (lab == value)
        if comp.sum() >= 2:
            out.append(comp)
    return out


def _candidate(comp: np.ndarray, side: str, noise: np.ndarray, clipped: np.ndarray,
               level: np.ndarray, background: float, panel_clipped_blocks: int,
               quiet_ratio: float) -> dict:
    hb, wb = noise.shape
    ys, xs = np.nonzero(comp)
    by0, by1, bx0, bx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    n = int(comp.sum())
    measured = np.isfinite(noise)
    fill = n / float((by1 - by0) * (bx1 - bx0))
    area_frac = n / float(measured.sum() or 1)
    ring = ndimage.binary_dilation(comp, iterations=_cells(1, 1)) & ~comp & measured
    region_noise = float(np.nanmedian(noise[comp]))
    region_level = float(np.median(level[comp]))
    ratio = region_noise / background
    ring_ratio = float(np.median(noise[ring]) / background) if ring.any() else None
    step = float(abs(region_level - np.median(level[ring]))) if ring.any() else None
    far = measured & ~ndimage.binary_dilation(comp, iterations=_cells(2, 1))
    peers = far & (np.abs(level - region_level) <= PEER_LEVEL)
    n_peers = int(peers.sum())
    peer_quiet = (float((noise[peers] <= quiet_ratio * background).mean())
                  if n_peers >= _cells(MIN_BLOCKS) else None)
    clip_frac = float(clipped[comp].mean())
    box = [bx0 * STRIDE, by0 * STRIDE, (bx1 - 1) * STRIDE + BLOCK, (by1 - 1) * STRIDE + BLOCK]

    refusal = ""
    if by0 == 0 or bx0 == 0 or by1 >= hb or bx1 >= wb:
        refusal = "touches_border"
    elif n < _cells(MIN_BLOCKS) or area_frac < MIN_AREA_FRAC:
        refusal = "too_small"
    elif min(by1 - by0, bx1 - bx0) < _cells(MIN_SIDE_BLOCKS, 1):
        refusal = "thin"
    elif area_frac > MAX_AREA_FRAC:
        refusal = "too_large"
    elif fill < MIN_FILL:
        refusal = "not_rectangular"
    elif side == "quiet" and peer_quiet is not None and peer_quiet > PEER_QUIET_MAX:
        refusal = "quiet_like_peers"
    elif side == "quiet" and not (NEAR_CLIP <= region_level <= 255 - NEAR_CLIP):
        refusal = "near_clipped"
    elif clip_frac >= 0.5 and panel_clipped_blocks - int((clipped[comp] >= 0.5).sum()) >= n:
        refusal = "clipped"
    score = float(abs(np.log(max(ratio, 1e-3))) * fill)
    return {"side": side, "box": box, "n_blocks": n, "area_frac": round(area_frac, 4),
            "fill": round(fill, 3), "noise_ratio": round(ratio, 4),
            "peer_quiet": None if peer_quiet is None else round(peer_quiet, 3),
            "n_peers": n_peers,
            "ring_ratio": None if ring_ratio is None else round(ring_ratio, 3),
            "level": round(region_level, 1),
            "intensity_step": None if step is None else round(step, 1),
            "clipped_frac": round(clip_frac, 3), "score": round(score, 3),
            "passed": not refusal, "refusal": refusal}


def patch_candidates(gray, *, valid: Optional[np.ndarray] = None,
                     quiet_ratio: float = QUIET_RATIO, sides=("quiet",)) -> dict:
    """Search one panel. `valid` is True where pixels may be read (text False).

    Always says what happened: `searched` False with a named `code`, or the
    background noise, the best candidates with their gate results, and
    `boxes` = [x0, y0, x1, y1] of every candidate that passed, per side."""
    g = _as_gray(gray)
    if min(g.shape[:2]) < MIN_SIDE:
        return {"searched": False, "found": False, "code": "too_small",
                "reason": f"short side {min(g.shape[:2])} px < {MIN_SIDE}"}
    noise, clipped, level = noise_map(g, valid)
    measured = np.isfinite(noise)
    if measured.sum() < 4 * _cells(MIN_BLOCKS):
        return {"searched": False, "found": False, "code": "masked",
                "reason": "too few readable blocks after the text mask"}
    unclipped = measured & (clipped < 0.5)
    background = float(np.median(noise[unclipped])) if unclipped.sum() >= _cells(MIN_BLOCKS) else 0.0
    if background < NOISE_FLOOR:
        return {"searched": False, "found": False, "code": "no_background_noise",
                "reason": f"background noise {background:.2f} < {NOISE_FLOOR}: nothing to compare against",
                "background_noise": round(background, 3)}
    panel_clipped_blocks = int((measured & (clipped >= 0.5)).sum())
    candidates = []
    for side in sides:
        if side not in ("quiet", "loud"):
            raise ValueError(f"unknown side {side!r}")
        ratios = (quiet_ratio,) + (tuple(CORE_RATIOS) if side == "quiet" else ())
        for r in ratios:
            mask = measured & ((noise <= r * background) if side == "quiet"
                               else (noise >= background / r))
            for comp in _components(mask, level if side == "quiet" else None):
                c = _candidate(comp, side, noise, clipped, level, background,
                               panel_clipped_blocks, quiet_ratio)
                c["threshold"] = r
                candidates.append(c)
    candidates.sort(key=lambda c: (not c["passed"], -c["score"]))
    # One region found at several thresholds is one candidate.
    kept: list = []
    for c in candidates:
        if not c["passed"] or not any(k["passed"] and k["side"] == c["side"]
                                      and _iou(k["box"], c["box"]) >= 0.5 for k in kept):
            kept.append(c)
    candidates = kept
    passed = [c for c in candidates if c["passed"]]
    boxes = {s: [c["box"] for c in passed if c["side"] == s] for s in sides}
    return {"searched": True, "found": bool(passed), "background_noise": round(background, 3),
            "n_candidates": len(candidates), "candidates": candidates[:TOP_N], "boxes": boxes,
            "refusals": _count(candidates)}


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _count(candidates: list[dict]) -> dict:
    out: dict[str, int] = {}
    for c in candidates:
        key = f"{c['side']}:{c['refusal'] or 'passed'}"
        out[key] = out.get(key, 0) + 1
    return out
