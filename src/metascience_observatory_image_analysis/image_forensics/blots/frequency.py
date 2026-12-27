"""Per-patch frequency descriptors for a single panel, with the field KEPT.

WHAT THIS IS FOR. Every detection tier in this package compares two things --
byte identity, perceptual hash, keypoint geometry, an intra-panel clone search
-- so a manipulation with no duplicated source is invisible to all of them.
`image_analysis` says so in its own output: "splices and contrast edits are not
examined". This module is the first reference-free measurement here: it
describes the high-frequency structure of one panel, patch by patch, so a
region that does not belong can be found as an outlier in its own panel.

WHAT IT COMPUTES. A high-pass residual, then per patch the magnitude spectrum
sampled on the periodic lattice where upsampling artefacts land. Generative
upsamplers (transposed convolutions, and the decoders of latent-diffusion
inpainters) leave energy at rational fractions of the sampling grid -- the
"checkerboard" -- which is absent from an optical image of a membrane. The
method is published: the peak-sampling idea is Bammey's *Synthbuster* (IEEE
OJSP 2024), the residual kernel and the texture framing are Mandelli et al.
(IEEE Access 2022, DOI 10.1109/ACCESS.2022.3179116), and the blot-specific
feature set is Cardenuto et al., *Explainable Artifacts for Synthetic Western
Blot Source Attribution* (IEEE WIFS 2024).

WRITTEN FROM THE PAPERS, NOT FROM THEIR CODE. `ai-wblots-detector` carries no
licence at any path in any commit of its history, so its expression of these
methods is all rights reserved and cannot be vendored or adapted. The
algorithms are not copyrightable; this is our implementation of them, and it
differs from theirs in two ways that matter:

* **The field is kept.** Their `patch_fft_peak_feats` tiles an image and then
  averages the per-patch spectra together, destroying the spatial dimension --
  which is right for "was this whole panel generated" and useless for "which
  part of this panel does not belong". `descriptor_field` returns one
  descriptor per patch position.
* **Non-square input works.** Their peak sampler builds coordinates from the
  width and then indexes rows with them, so it raises `IndexError` on any
  non-square image and is only safe behind a square centre crop. Blot strips
  are overwhelmingly non-square, and a centre crop discards most of a wide gel,
  so the axes are kept straight here and there is a test for it.

NOTHING HERE IS CALIBRATED YET. No threshold, no verdict, no severity. It is
an instrument for the fragility measurement in
`docs/datasets/blot-frequency-*.md`: the artefact these descriptors key on is
high-frequency, and our panels arrive JPEG-recompressed and downscaled out of
PDFs, which is exactly the operation that destroys high-frequency structure.
Whether the signal survives that is the question this module exists to answer,
and the honest answer may be no.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .common import Refusal, robust_z


def _code(code: str) -> str:
    """A `common.REFUSAL_CODES` member, validated (an unknown code raises)."""
    return Refusal(code, "").code

#: Mandelli et al.'s 4-neighbour high-pass kernel: the residual is the image
#: minus its own local mean, which suppresses content and leaves sensor and
#: synthesis noise. Chosen over a Gaussian because it is the one their measured
#: results use, and over a wavelet because it costs one convolution.
_RESIDUAL_KERNEL = np.array([[0.0, 0.25, 0.0],
                             [0.25, 0.0, 0.25],
                             [0.0, 0.25, 0.0]], dtype=np.float64)

#: Fractions of the sampling frequency at which upsampling artefacts land. A
#: stride-2 transposed convolution repeats at Nyquist/2, stacked stages at
#: Nyquist/4 and Nyquist/8; the DC-adjacent terms are deliberately excluded
#: because panel content dominates them.
_LATTICE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)

#: Patches smaller than this cannot carry a meaningful spectrum: a 16x16 window
#: has 8 frequency bins per axis, so the lattice positions collide.
MIN_PATCH_PX = 24


@dataclass(frozen=True)
class Field:
    """Per-patch descriptors over one panel, with their positions.

    `values` is (n_rows, n_cols, n_features); `origins` gives each patch's
    (row, col) top-left in the source panel, so a finding can be located.
    `reason` is non-empty exactly when `values` is empty -- a panel too small
    or too flat to describe is a NAMED refusal, never an all-zero field that
    would read as "described, and unremarkable".
    """

    values: np.ndarray
    origins: np.ndarray
    patch_px: int
    stride_px: int
    reason: str = ""
    eligible: np.ndarray | None = None
    #: `common.REFUSAL_CODES` member when refused, "" otherwise.
    code: str = ""

    @property
    def ok(self) -> bool:
        return self.values.size > 0


def residual(gray: np.ndarray) -> np.ndarray:
    """High-pass residual of a 2-D greyscale array, as float64 in [-1, 1]."""
    from scipy.ndimage import convolve

    img = np.asarray(gray, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"residual expects a 2-D array, got shape {img.shape}")
    if img.max() > 1.0:
        img = img / 255.0
    return img - convolve(img, _RESIDUAL_KERNEL, mode="reflect")


@lru_cache(maxsize=16)
def _lattice_indices(n_rows: int, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Row/col indices of the artefact lattice in a SHIFTED spectrum.

    Built per axis from that axis's own length -- the bug this function exists
    not to have. The centre of an `fftshift`ed spectrum is DC, so a fraction f
    of Nyquist sits at centre +- f * (n // 2).
    """
    rows, cols = [], []
    r0, c0 = n_rows // 2, n_cols // 2
    for fr in _LATTICE_FRACTIONS:
        dr = int(round(fr * (n_rows // 2)))
        dc = int(round(fr * (n_cols // 2)))
        for sr in (-1, 1):
            for sc in (-1, 1):
                for r, c in ((r0 + sr * dr, c0), (r0, c0 + sc * dc),
                             (r0 + sr * dr, c0 + sc * dc)):
                    if 0 <= r < n_rows and 0 <= c < n_cols:
                        rows.append(r)
                        cols.append(c)
    seen: dict[tuple[int, int], None] = {}
    for r, c in zip(rows, cols):
        seen.setdefault((r, c), None)
    pairs = sorted(seen)
    return (np.array([r for r, _ in pairs], dtype=np.intp),
            np.array([c for _, c in pairs], dtype=np.intp))


def descriptor(patch: np.ndarray) -> np.ndarray:
    """Lattice-sampled spectrum of one residual patch, scale-normalised.

    Each sample is divided by the patch's own mean magnitude, so the descriptor
    describes the SHAPE of the spectrum rather than the patch's contrast -- a
    dark exposure and a bright one of the same membrane must not separate.
    """
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch)))
    mean = float(spec.mean())
    if not np.isfinite(mean) or mean <= 0:
        return np.zeros(len(_lattice_indices(*spec.shape)[0]), dtype=np.float64)
    rows, cols = _lattice_indices(*spec.shape)
    return spec[rows, cols] / mean


def descriptor_field(gray: np.ndarray, *, patch_px: int = 32,
                     stride_px: int = 16, valid=None) -> Field:
    """Descriptors for every patch position over one panel.

    Refuses BY NAME rather than degrading: a panel smaller than one patch has
    no field, and saying so is not the same as saying it looks authentic.
    """
    from ..text_regions import require_spatial_eligibility
    require_spatial_eligibility('frequency', valid)
    img = np.asarray(gray)
    if img.ndim != 2:
        return Field(np.empty((0, 0, 0)), np.empty((0, 2), dtype=int),
                     patch_px, stride_px, reason="not a 2-D greyscale panel", code=_code("not_2d"))
    if patch_px < MIN_PATCH_PX:
        return Field(np.empty((0, 0, 0)), np.empty((0, 2), dtype=int),
                     patch_px, stride_px,
                     reason=f"patch {patch_px} px is under the {MIN_PATCH_PX} px floor",
                     code=_code("patch_below_floor"))
    h, w = img.shape
    if h < patch_px or w < patch_px:
        return Field(np.empty((0, 0, 0)), np.empty((0, 2), dtype=int),
                     patch_px, stride_px,
                     reason=(f"panel {w}x{h} is smaller than one {patch_px} px patch "
                             "-- too small to describe, NOT clean"), code=_code("too_small"))
    from ..sample_validity import neighborhood
    safe = neighborhood(valid, _RESIDUAL_KERNEL.shape[0]//2)
    res = residual(img)
    tops = list(range(0, h - patch_px + 1, stride_px))
    lefts = list(range(0, w - patch_px + 1, stride_px))
    rows = []
    origins = []
    eligible = []
    for top in tops:
        row = []
        eligible_row = []
        for left in lefts:
            allowed = safe is None or safe[top:top+patch_px,left:left+patch_px].all()
            eligible_row.append(bool(allowed))
            row.append(descriptor(res[top:top + patch_px, left:left + patch_px]) if allowed else None)
            origins.append((top, left))
        rows.append(row)
        eligible.append(eligible_row)
    eligible = np.asarray(eligible, bool)
    if not eligible.any():
        return Field(np.empty((0,0,0)), np.empty((0,2),dtype=int), patch_px, stride_px,
                     reason='insufficient_nontext_support', eligible=eligible,
                     code=_code('insufficient_nontext_support'))
    prototype = next(value for row in rows for value in row if value is not None)
    rows = [[np.zeros_like(prototype) if value is None else value for value in row] for row in rows]
    return Field(np.asarray(rows, dtype=np.float64),
                 np.asarray(origins, dtype=int), patch_px, stride_px, eligible=eligible)


def anomaly_map(field: Field) -> np.ndarray:
    """Per-patch distance from the panel's OWN typical descriptor.

    The panel is its own control, which is the whole point: no reference image,
    no duplicate source, and no cross-corpus calibration that a differently
    compressed journal figure would invalidate. Robust centre and scale (median
    and MAD) so that a large pasted region cannot drag the baseline onto
    itself.
    """
    if not field.ok:
        return np.empty((0, 0))
    flat = field.values.reshape(-1, field.values.shape[-1])
    eligible = np.ones(flat.shape[0], bool) if field.eligible is None else field.eligible.ravel()
    samples = flat[eligible]
    if not samples.size:
        return np.empty((0, 0))
    z = robust_z(flat, reference=samples, axis=0)
    result = np.median(z, axis=1)
    result[~eligible] = np.nan  # Missing measurement, never a zero anomaly.
    return result.reshape(field.values.shape[:2])
