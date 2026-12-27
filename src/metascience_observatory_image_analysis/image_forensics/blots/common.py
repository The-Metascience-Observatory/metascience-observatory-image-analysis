"""What the blot instruments share: the within-panel robust z, the
text-exclusion adapter, and named refusals."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import text_regions as _tr

#: Every refusal an instrument here can return, by CODE. A refusal is a
#: measurement that did not happen, and it is never an empty result: "too
#: small to scan" read as "scanned, nothing found" is the error this package
#: exists to catch in papers (LESSONS section 1). The human sentence lives in
#: `Refusal.detail` / the instruments' `reason`; consumers count by code.
REFUSAL_CODES = (
    "not_2d",                        # input is not a 2-D greyscale array
    "too_small",                     # under the instrument's size floor
    "too_short_along",               # seams: too few pixels along the seam axis
    "too_narrow",                    # seams: no room for the +/- window
    "no_room_inside_margin",         # seams: nothing left inside the border margin
    "patch_below_floor",             # frequency: requested patch under MIN_PATCH_PX
    "insufficient_nontext_support",  # text exclusion left too few pixels
    "text_mask_unavailable",         # enforced text policy, and no usable mask
    "image_unreadable",              # the parent's file did not decode
    "typer_not_run",                 # no panel model and no typed crops: NOT "no blots"
    "detector_unavailable",          # the panel model was asked and could not answer
    "no_band_rows_found",            # a learned Blots box with no strip in it
)


@dataclass(frozen=True)
class Refusal:
    code: str
    detail: str

    def __post_init__(self):
        if self.code not in REFUSAL_CODES:
            raise ValueError(f"unknown blot refusal code {self.code!r}")


#: A MAD this small is floating-point residue, not spread. MEASURED
#: 2026-10-01 on the Berrio dev blot pass: with a text mask applied, a seam
#: field whose lines mostly carry NO step had a MAD of ~1e-17 instead of 0,
#: passed the old `mad > 0` guard, and scored a line at ~1e14 -- 71 of 3,226
#: measured blot regions (2.2%) topped 1e3 that way. The instruments' units
#: (intensity in [0, 1], scale-free spectra) put real spread many orders
#: above this.
MAD_FLOOR = 1e-9


def robust_z(values: np.ndarray, reference: Optional[np.ndarray] = None,
             axis: Optional[int] = None) -> np.ndarray:
    """|values - median| in MAD units: the panel as its own control.

    The centre and scale come from `reference` (default: `values` itself), so
    a caller can exclude ineligible samples from the baseline and still score
    every sample against it. A MAD at or under MAD_FLOOR scales by 1 rather
    than dividing by (nearly) zero. `axis` is the axis the median runs over
    (None: all of it).
    """
    values = np.asarray(values)
    if values.size == 0:
        return values
    ref = values if reference is None else np.asarray(reference)
    centre = np.median(ref, axis=axis)
    mad = np.median(np.abs(ref - centre), axis=axis)
    return np.abs(values - centre) / np.where(mad > MAD_FLOOR, mad, 1.0)


# ---------------------------------------------------------------------------
# Text exclusion
# ---------------------------------------------------------------------------

#: The strip matcher's text consumer. NOT in `text_regions.CONSUMERS`, on
#: purpose: that tuple is in the detector fingerprint and `retain.make_stamp`
#: records a policy for every name in it, so registering a name there makes
#: every retained image run in every corpus stale. It is registered there
#: when the strip matcher becomes a detector tier; until then the policy is
#: resolved here, from the same environment variable and default.
STRIP_CONSUMER = "blot_strips"

#: A REGISTERED consumer name, used only to carry an already-resolved mode
#: through `text_regions.Eligibility`, whose `policy()` refuses unknown names.
#: An explicit off / diagnostic / enforce mode resolves to itself for every
#: registered consumer, so which one carries it cannot change the answer
#: (pinned in tests/test_blots_common.py); what this buys is the shared
#: decoding -- measured / unavailable / excessive / invalid -- unchanged.
_POLICY_CARRIER = "seams"


def strip_policy(mode: Optional[str] = None) -> str:
    """`text_regions.policy` for STRIP_CONSUMER."""
    mode = mode or os.environ.get("METASCIENCE_TEXT_EXCLUSION", _tr.DEFAULT_POLICY)
    if mode not in ("off", "diagnostic", "validated", "enforce"):
        raise ValueError("text exclusion must be off, diagnostic, validated or enforce")
    if mode == "validated":
        return "enforce" if STRIP_CONSUMER in _tr.ACCEPTED_CONSUMERS else "diagnostic"
    return mode


class StripEligibility(_tr.Eligibility):
    """`text_regions.Eligibility` for the strip matcher: the same decoding,
    `valid()` and `require()`, under STRIP_CONSUMER's own policy."""

    def __init__(self, record, mode: Optional[str] = None):
        super().__init__(record, _POLICY_CARRIER, strip_policy(mode))
        self.consumer = STRIP_CONSUMER


def eligibility(record, consumer: str, mode: Optional[str] = None) -> _tr.Eligibility:
    """The eligibility a blot instrument reads for one retained localization
    record: `seams` / `frequency` are registered consumers, `blot_strips` is
    resolved here."""
    if consumer == STRIP_CONSUMER:
        return StripEligibility(record, mode)
    return _tr.Eligibility(record, consumer, mode)


def load_retained_record(paper_dir, ref: dict) -> dict:
    """The text localization a run retained for one panel, read from THIS
    paper directory.

    `ref['path']` is absolute and names the run's work directory, which does
    not survive a move: every Berrio index points into a scratch tree that was
    deleted on 2026-10-01. The record is found by file name under
    `panels/text_regions/` instead and checked against the sha256 the run
    recorded, so a rebased path can never hand back a different record.
    Raises OSError / ValueError; callers turn that into a named refusal."""
    import hashlib
    import json
    from pathlib import Path
    path = Path(paper_dir) / "panels" / "text_regions" / Path(str(ref["file"])).name
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != ref.get("sha256"):
        raise ValueError("retained text localization does not match the run's sha256")
    return json.loads(content)


def require_valid(consumer: str, *masks) -> None:
    """`text_regions.require_spatial_eligibility`, for STRIP_CONSUMER too: an
    instrument handed raw pixels under an enforced policy must have been
    handed the mask with them."""
    if consumer != STRIP_CONSUMER:
        _tr.require_spatial_eligibility(consumer, *masks)
    elif strip_policy() == "enforce" and any(m is None for m in masks):
        raise _tr.TextExclusionIncomplete(f"{consumer}:required_spatial_eligibility_missing")
