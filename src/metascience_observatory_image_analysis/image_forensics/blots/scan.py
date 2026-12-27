"""The blot pass: one swept paper in, one stamped sidecar out.

Reads what the image track already wrote for a paper -- `panel_index.json`,
the parent PNGs, the retained text localizations -- and writes, under
`panels/blots/`:

    blot_scan.json        stamp, coverage, parents, regions (with seams and,
                          opted in, frequency), pair counts
    blot_pairs.jsonl.gz   one row per compared strip pair, the raw
                          `strips.compare` measurements; the first line is the
                          same stamp

`panels/blots/` and not `panels/`: `Archive.freeze_items` sweeps
`panels/*.json` into every later archive, and this is a research sidecar.

NO THRESHOLDS. Nothing here says whether a pair is a copy: the rows carry
shape and grain, and the rule that turns them into candidates is calibrated
on the Berrio dev half by `blots/score.py`, separately, so recalibrating
never invalidates a scan (score.py is not in `SCAN_FILES`).

NOT IN THE DETECTOR FINGERPRINT. This pass derives from a run; it does not
change one. Its own stamp records which run it read (`derived_from`, the
`sweep` block of `image_track_status.json`, the authority -- LESSONS 10), the
code that produced it, the panel model, the text policies and its options; a
sidecar whose stamp differs from the one this code would write is stale and
is rewritten, and `load_current` refuses to hand it to a reader.

EVERY ABSENCE IS NAMED: a paper with no run is `not_run` with a code; a
parent not scanned is counted by reason; an instrument that could not run on
a region says why; a paper whose pairs exceed the budget is `complete:
false` and is never read as clean.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import common, regions as R

SCHEMA = 1
SIDECAR_DIR = Path("panels") / "blots"
SIDECAR = "blot_scan.json"
PAIRS = "blot_pairs.jsonl.gz"
#: The files whose code decides what a scan WRITES. `score.py` is absent on
#: purpose: a new scoring rule must not make every scan stale.
SCAN_FILES = ("common.py", "regions.py", "scan.py", "seams.py", "strips.py", "frequency.py")
#: Package files outside `blots/` whose code also decides the output.
DEP_FILES = ("panel_detector.py", "text_regions.py", "sample_validity.py", "figure_context.py")
#: MEASURED 2026-09-28 (Berrio dev, v3 harness): the largest paper had 172
#: strips and 14,489 pairs in 325 s. The budget clears it with room; a paper
#: over it is `complete: false`, with the count it did not compare.
DEFAULT_MAX_PAIRS = 25_000
SEAM_TOP_N = 3
#: blot_frequency is chance at a quarter scale (docs/datasets/blot-frequency-
#: fragility-2026-09-13.md); it reads the parent, never a crop.
FREQUENCY_MIN_LONG_SIDE = 256
FREQUENCY_PATCH_PX, FREQUENCY_STRIDE_PX = 32, 16
#: How the pass reads a parent: what the Berrio calibration read
#: (strip_eval.py, 2026-09-28). The colour decode only binds the retained
#: text mask to these pixels (its `pixel_sha256`).
GRAY_SOURCE = "cv2.imread(IMREAD_GRAYSCALE)"
#: A learned blot region whose area the text mask covers at least this much
#: is counted in coverage: the mask is then removing the blot, not a label.
TEXT_SHARE_ALARM = 0.25
#: The pass did not run on a paper, and why. Distinct from an instrument's
#: refusal (`common.REFUSAL_CODES`): these are facts about the RUN it reads.
NOT_RUN_CODES = ("no_status", "run_refused", "run_failed", "run_unfinished",
                 "no_panel_index", "panel_index_unreadable")


@dataclass(frozen=True)
class ScanOptions:
    max_pairs: int = DEFAULT_MAX_PAIRS
    include_frequency: bool = False


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha() -> str:
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in SCAN_FILES:
        h.update(name.encode() + b"\0" + (here / name).read_bytes() + b"\0")
    return h.hexdigest()


def dep_shas() -> dict[str, str]:
    pkg = Path(__file__).resolve().parent.parent
    return {name: _sha_file(pkg / name) for name in DEP_FILES}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def run_identity(paper_dir: Path) -> tuple[Optional[dict], Optional[dict]]:
    """(derived_from, None) for a paper the image track ran on, or
    (None, {"code", "detail"}) saying why there is nothing to read."""
    from ..retain import DONE_OUTCOMES, TRACK_FAILURES
    panels = Path(paper_dir) / "panels"
    try:
        status = json.loads((panels / "image_track_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {"code": "no_status", "detail": "no readable panels/image_track_status.json"}
    sweep = status.get("sweep") if isinstance(status, dict) else None
    if not isinstance(sweep, dict):
        return None, {"code": "no_status", "detail": "image_track_status.json has no sweep stamp"}
    outcome = sweep.get("outcome")
    if outcome in TRACK_FAILURES:
        return None, {"code": "run_failed", "detail": str(outcome)}
    if outcome == "refused":
        return None, {"code": "run_refused", "detail": str(status.get("refusal_subtype"))}
    if outcome not in DONE_OUTCOMES:
        return None, {"code": "run_unfinished", "detail": str(outcome)}
    index = panels / "panel_index.json"
    if not index.exists():
        return None, {"code": "no_panel_index", "detail": "the run left no panel_index.json"}
    return {"sweep_block_sha256": _digest(sweep), "sweep_id": sweep.get("sweep_id"),
            "execution_id": sweep.get("execution_id"), "completed_at": sweep.get("completed_at"),
            "detector_fingerprint": (sweep.get("detector") or {}).get("fingerprint"),
            "inputs_digest": sweep.get("inputs_digest"),
            "panel_detector": (sweep.get("flags") or {}).get("panel_detector"),
            "panel_detector_weights_sha256": (sweep.get("flags") or {}).get("panel_detector_weights_sha256"),
            "panel_index_sha256": _sha_file(index)}, None


def text_policies() -> dict[str, str]:
    from ..text_regions import policy
    return {common.STRIP_CONSUMER: common.strip_policy() + " (local; not in text_regions.CONSUMERS)",
            "seams": policy("seams"), "frequency": policy("frequency")}


#: The alignment search on the CPU (numpy): the identity every scan before
#: the device path carried, unchanged, so their sidecars stay current.
CPU_NCC = {"device": "cpu", "path": "numpy"}
#: Pairs per alignment-search call: large enough that a device batch is not
#: launch-bound, small enough that a chunk's crops stay a few hundred MB.
PAIR_CHUNK = 2000


def ncc_identity(execution) -> dict:
    """The stamp entry for where the alignment search runs (a `compute`
    Execution of workload `blot_ncc`). CPU and device answers differ by
    rounding, so they are distinct identities, as for every workload."""
    if execution is None or execution.device == "cpu":
        return dict(CPU_NCC)
    from ...compute.blot_ncc import ALGORITHM
    return {"device": execution.device, "workload": "blot_ncc", "qualified": bool(execution.qualified),
            "algorithm": ALGORITHM}


def expected_stamp(paper_dir: Path, options: ScanOptions, model: dict, ncc: dict = CPU_NCC) -> dict:
    """The stamp a scan of `paper_dir` by THIS code would carry (less the
    frozen-code record, which says where the code ran, not what it is)."""
    derived, _ = run_identity(paper_dir)
    return {"schema": SCHEMA, "blot_code_sha": code_sha(), "deps": dep_shas(),
            "derived_from": derived, "panel_model": model, "text": text_policies(),
            "gray_source": GRAY_SOURCE, "ncc_execution": ncc,
            "options": asdict(options)}


_STALE_ORDER = (("derived_from", "stale:run"), ("schema", "stale:code"), ("blot_code_sha", "stale:code"),
                ("deps", "stale:code"), ("gray_source", "stale:code"),
                ("ncc_execution", "stale:execution"), ("panel_model", "stale:model"),
                ("text", "stale:text_policy"), ("options", "stale:options"))


def is_current(paper_dir: Path, options: ScanOptions, model: dict, ncc: dict = CPU_NCC) -> str:
    """`current`, `no_sidecar`, `incomplete`, or `stale:<what>` -- run, code,
    execution, model, text_policy, options. `incomplete`: the pair file is
    missing or carries another stamp (the two-file write did not finish), or
    the scan met a TRANSIENT refusal -- the panel model unavailable, CRAFT
    failing on a parent -- which a later run may not meet, so it is retried."""
    d = Path(paper_dir) / SIDECAR_DIR
    try:
        side = json.loads((d / SIDECAR).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "no_sidecar"
    have = side.get("stamp") or {}
    want = expected_stamp(paper_dir, options, model, ncc)
    for key, verdict in _STALE_ORDER:
        if have.get(key) != want.get(key):
            return verdict
    if side.get("transient_refusals"):
        return "incomplete"
    if side.get("state") == "ran":
        try:
            with gzip.open(d / PAIRS, "rt", encoding="utf-8") as fh:
                header = json.loads(fh.readline())
        except (OSError, ValueError, EOFError):
            return "incomplete"
        if header.get("stamp") != have:
            return "incomplete"
    return "current"


class StaleSidecar(RuntimeError):
    pass


class CodeChanged(RuntimeError):
    """The blot code on disk changed while a paper was being scanned: its
    answer came from code the stamp would not name, so nothing is written."""


def load_current(paper_dir: Path, options: ScanOptions, model: dict, ncc: dict = CPU_NCC) -> dict:
    """The sidecar, only if it is what this code would write now."""
    state = is_current(paper_dir, options, model, ncc)
    if state != "current":
        raise StaleSidecar(f"{paper_dir}: blot scan is {state}")
    return json.loads((Path(paper_dir) / SIDECAR_DIR / SIDECAR).read_text(encoding="utf-8"))


def iter_pairs(paper_dir: Path):
    """The pair rows of a sidecar, without its header line."""
    with gzip.open(Path(paper_dir) / SIDECAR_DIR / PAIRS, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            yield json.loads(line)


# ---------------------------------------------------------------------------
# Text eligibility per parent
# ---------------------------------------------------------------------------

def _text_record(paper_dir: Path, parent: R.Parent, bgr: np.ndarray,
                 localize: Optional[Callable[[np.ndarray], Optional[dict]]]) -> tuple[Optional[dict], str]:
    """(localization record for THESE pixels or None, where it came from)."""
    from ..text_regions import PreparedImage
    pixel_sha = PreparedImage.from_bgr(bgr).pixel_sha256
    ref = parent.record.get("text_regions")
    why = "no_retained_localization"
    if ref:
        try:
            rec = common.load_retained_record(paper_dir, ref)
        except (OSError, ValueError, KeyError) as exc:
            rec, why = None, f"retained_unreadable:{type(exc).__name__}"
        if rec is not None:
            if rec.get("pixel_sha256") == pixel_sha:
                return rec, "retained"
            why = "retained_for_other_pixels"
    if localize is not None:
        rec = localize(bgr)
        if rec is not None:
            return rec, "in_pass"
    return None, why


def _valid(eligibility, shape) -> tuple[Optional[np.ndarray], Optional[str]]:
    """(valid mask or None, refusal detail when an enforced policy has no mask)."""
    from ..text_regions import TextExclusionIncomplete
    try:
        return eligibility.valid(shape=shape), None
    except TextExclusionIncomplete as exc:
        return None, str(exc) or str(eligibility.reason)


# ---------------------------------------------------------------------------
# Instruments on regions
# ---------------------------------------------------------------------------

def _seams(gray: np.ndarray, valid: Optional[np.ndarray], box) -> dict:
    from . import seams as S
    r0, c0, r1, c1 = box
    f = S.seam_field(gray[r0:r1, c0:c1], axis="vertical",
                     valid=None if valid is None else valid[r0:r1, c0:c1])
    if not f.ok:
        return {"state": "refused", "code": f.code, "detail": f.reason}
    top = []
    for x0, _y0, x1, _y1 in S.seam_boxes(f, (r1 - r0, c1 - c0), top_n=SEAM_TOP_N):
        i = int(np.searchsorted(f.positions, (x0 + x1) // 2))
        i = min(max(i, 0), f.positions.size - 1)
        top.append({"x": int(c0 + f.positions[i]), "score": round(float(f.score[i]), 4),
                    "coherence": round(float(f.coherence[i]), 4),
                    "intensity_step": round(float(f.intensity_step[i]), 5),
                    "noise_step": round(float(f.noise_step[i]), 5)})
    return {"state": "ran", "n_lines": int(f.positions.size), "top": top,
            "grid_aligned_fraction": round(f.grid_aligned_fraction(), 3)}


def _frequency_field(gray: np.ndarray, valid: Optional[np.ndarray]) -> dict:
    from . import frequency as F
    if max(gray.shape) < FREQUENCY_MIN_LONG_SIDE:
        return {"state": "refused", "code": "too_small",
                "detail": f"parent long side {max(gray.shape)} px < {FREQUENCY_MIN_LONG_SIDE}"}
    f = F.descriptor_field(gray, patch_px=FREQUENCY_PATCH_PX, stride_px=FREQUENCY_STRIDE_PX, valid=valid)
    if not f.ok:
        return {"state": "refused", "code": f.code, "detail": f.reason}
    z = F.anomaly_map(f).ravel()
    centres = f.origins + f.patch_px / 2.0
    return {"state": "ran", "z": z, "centres": centres}


def _frequency_in(field: dict, box) -> dict:
    if field["state"] != "ran":
        return {k: v for k, v in field.items()}
    r0, c0, r1, c1 = box
    cy, cx = field["centres"][:, 0], field["centres"][:, 1]
    inside = (cy >= r0) & (cy < r1) & (cx >= c0) & (cx < c1)
    z = field["z"]
    zin, zout = z[inside & np.isfinite(z)], z[~inside & np.isfinite(z)]
    if not zin.size:
        return {"state": "refused", "code": "too_small", "detail": "no eligible patch centred in the region"}
    return {"state": "ran", "n_inside": int(zin.size), "n_outside": int(zout.size),
            "median_z_inside": round(float(np.median(zin)), 4),
            "median_z_outside": round(float(np.median(zout)), 4) if zout.size else None}


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

def _region_id(parent: R.Parent, region: R.Region) -> str:
    key = f"{parent.record.get('content_sha256') or parent.uid}|{list(region.box)}|{region.basis}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _count(bucket: dict, state: str, code: Optional[str] = None) -> None:
    bucket[state] = bucket.get(state, 0) + 1
    if code:
        codes = bucket.setdefault("codes", {})
        codes[code] = codes.get(code, 0) + 1


def scan_paper(paper_dir: Path, options: ScanOptions = ScanOptions(), *,
               detect: Optional[Callable[[Path], dict]] = None, model: Optional[dict] = None,
               localize: Optional[Callable[[np.ndarray], Optional[dict]]] = None,
               search: Optional[Callable[[list], list]] = None, ncc: dict = CPU_NCC,
               device_refused: Optional[str] = None) -> dict:
    """Scan one swept paper and write its sidecar; returns the sidecar.

    `search(items)` is the device alignment search (`compute.blot_ncc`) and
    `ncc` its identity for the stamp; both default to the CPU.

    `detect(png) -> seg` is the panel model (`panel_detector.detect_panels_png`
    bound to its weights) and `model` its identity for the stamp; both None
    when no model is installed. `localize(bgr) -> record` produces a text
    localization for a parent the run kept none for (`tiny`, `tile_member`):
    `TextRegionStore().localize` in production, a fake in tests."""
    import cv2
    from ...atomicio import _unique_tmp, atomic_write_text
    from ..text_regions import Eligibility
    from . import strips as ST
    from ..frozen_code import current as frozen_identity

    t0 = time.monotonic()
    paper_dir = Path(paper_dir)
    model = model or {"state": "not_run", "reason": "no panel model installed"}
    out_dir = paper_dir / SIDECAR_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = {**expected_stamp(paper_dir, options, model, ncc)}
    derived, not_run = run_identity(paper_dir)
    side: dict[str, Any] = {"schema": SCHEMA, "stamp": stamp, "frozen_code": frozen_identity()}
    if not_run is None:
        try:
            index = json.loads((paper_dir / "panels" / "panel_index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            not_run, index = {"code": "panel_index_unreadable", "detail": f"{type(exc).__name__}: {exc}"}, None
    if not_run is not None:
        side.update(state="not_run", not_run=not_run, complete=False,
                    seconds=round(time.monotonic() - t0, 2))
        (out_dir / PAIRS).unlink(missing_ok=True)
        atomic_write_text(out_dir / SIDECAR, json.dumps(side, indent=1, default=str))
        return side

    used: set = set()
    detect = cached_detector(detect, out_dir, model, used)
    parents, not_scanned = R.select_parents(index, paper_dir / "panels")
    cov: dict[str, Any] = {"parents": {"scanned": 0, "not_scanned": dict(not_scanned)},
                           "text": {}, "learned": {}, "strips": {"n_strips": 0}, "seams": {},
                           "frequency": {} if options.include_frequency else {"not_run": "option_off"}}
    transient: Counter = Counter()
    grays: dict[str, np.ndarray] = {}
    strip_valid: dict[str, Optional[np.ndarray]] = {}
    parent_rows, region_rows, strip_regions = [], [], []
    for parent in parents:
        row: dict[str, Any] = {"uid": parent.uid, "panel_id": parent.panel_id,
                               "skip_reason": parent.skip_reason,
                               "figure_labels": parent.figure_labels}
        parent_rows.append(row)
        gray = cv2.imread(str(parent.png), cv2.IMREAD_GRAYSCALE)
        bgr = cv2.imread(str(parent.png), cv2.IMREAD_COLOR)
        if gray is None or bgr is None or bgr.shape[:2] != gray.shape:
            row["refused"] = {"code": "image_unreadable", "detail": str(parent.png.name)}
            _count(cov["parents"], "refused", "image_unreadable")
            continue
        cov["parents"]["scanned"] += 1
        row["shape"] = list(gray.shape)
        record, source = _text_record(paper_dir, parent, bgr, localize)
        if source == "in_pass" and record.get("status") != "measured":
            # CRAFT ran and failed on these pixels; failures are not cached,
            # so a later scan may succeed.
            transient["text_localization_failed"] += 1
        row["text_source"] = source
        cov["text"][source] = cov["text"].get(source, 0) + 1
        vs, why_s = _valid(common.eligibility(record, common.STRIP_CONSUMER), gray.shape)
        vseam, why_seam = _valid(Eligibility(record, "seams"), gray.shape)

        arm = R.learned_blots(parent, gray.shape, detect, index)
        row["learned"] = {"state": arm.state, "source": arm.source, "n_boxes": len(arm.boxes),
                          "n_below_side_floor": arm.n_below_side_floor,
                          **({"code": arm.refusal.code, "detail": arm.refusal.detail} if arm.refusal else {})}
        _count(cov["learned"], arm.state, arm.refusal.code if arm.refusal else None)
        if arm.refusal and arm.refusal.code == "detector_unavailable":
            # MEASURED 2026-10-01: under host memory pressure the panel
            # model's admission times out (120 s) and the arm is refused.
            # That is the machine's state, not the paper's.
            transient["detector_unavailable"] += 1

        if why_s is not None:
            scan = ST.StripScan([], common.Refusal("text_mask_unavailable", why_s))
        else:
            scan = ST.scan_strips(gray, cv2, valid=vs)
        row["strips"] = {"n": len(scan.strips),
                         **({"code": scan.refusal.code, "detail": scan.refusal.detail} if scan.refusal else {})}
        _count(cov["strips"], "refused" if scan.refusal else "ran",
               scan.refusal.code if scan.refusal else None)
        cov["strips"]["n_strips"] += len(scan.strips)
        grays[parent.uid], strip_valid[parent.uid] = gray, vs

        freq = None
        if options.include_frequency:
            vf, why_f = _valid(Eligibility(record, "frequency"), gray.shape)
            freq = ({"state": "refused", "code": "text_mask_unavailable", "detail": why_f}
                    if why_f is not None else _frequency_field(gray, vf))
            _count(cov["frequency"], freq["state"], freq.get("code"))

        for region in R.merge_regions(parent.uid, scan.strips, arm):
            rid = _region_id(parent, region)
            rrow: dict[str, Any] = {"region_id": rid, "uid": parent.uid, "box": list(region.box),
                                    "basis": region.basis}
            if region.learned_box is not None:
                rrow["learned_confidence"] = arm.boxes[region.learned_box].get("confidence")
                rrow["learned_below_side_floor"] = arm.boxes[region.learned_box]["below_side_floor"]
            if region.refusal:
                rrow["refusal"] = {"code": region.refusal.code, "detail": region.refusal.detail}
            if vs is not None:
                # Share of the region the strip consumer's text mask removes.
                # MEASURED 2026-10-01 on Berrio (121 papers): CRAFT calls band
                # pairs text often enough that 21 band rows inside run-typed
                # Blots crops, in 13 papers, vanished under the mask
                # (10.1038/srep08415 Fig 3's beta-actin: both bands boxed as
                # a word). Kept on every region so the loss stays visible.
                r0, c0, r1, c1 = region.box
                rrow["text_share"] = round(float((~vs[r0:r1, c0:c1]).mean()), 4) if r1 > r0 and c1 > c0 else None
            if region.strip is not None:
                s = region.strip
                rrow["strip"] = {"band_h": s.band_h, "band_w": s.band_w, "n_lanes": s.n_blobs,
                                 "softness": round(s.softness, 4)}
                strip_regions.append((len(strip_regions), parent, region, rid))
            if why_seam is not None:
                rrow["seams"] = {"state": "refused", "code": "text_mask_unavailable", "detail": why_seam}
            else:
                rrow["seams"] = _seams(gray, vseam, region.box)
            _count(cov["seams"], rrow["seams"]["state"], rrow["seams"].get("code"))
            if freq is not None:
                rrow["frequency"] = _frequency_in(freq, region.box)
            region_rows.append(rrow)
            if region.basis != "band_rows" and (rrow.get("text_share") or 0) >= TEXT_SHARE_ALARM:
                cov["text"]["learned_regions_mostly_text"] = cov["text"].get("learned_regions_mostly_text", 0) + 1

    # Pairs: learned-backed strips first, so a truncated paper loses the
    # band-row-only tail, never the blots the model also saw.
    ordered = sorted(strip_regions, key=lambda t: (t[2].basis != "both", t[0]))
    excluded: Counter = Counter()
    todo = []
    for i in range(len(ordered)):
        _, pa, ra, ida = ordered[i]
        for j in range(i + 1, len(ordered)):
            _, pb, rb, idb = ordered[j]
            why = R.pair_exclusion(pa, ra, pb, rb)
            if why:
                excluded[why] += 1
            else:
                todo.append((pa, ra, ida, pb, rb, idb))
    compared = todo[:max(0, int(options.max_pairs))]
    errors = 0
    by_device: Counter = Counter()
    fallback: Counter = Counter()
    crops: dict = {}
    if device_refused:
        fallback[str(device_refused)[:160]] += 1
        transient["device_fallback"] += 1

    class _DeviceFailed(Exception):
        pass

    def on_device(items):
        try:
            return search(items)
        except Exception as exc:  # noqa: BLE001 -- re-raised, tagged as the device's
            raise _DeviceFailed(f"{type(exc).__name__}: {exc}") from exc

    def measure(chunk):
        args = [(grays[pa.uid], ra.strip, strip_valid[pa.uid], grays[pb.uid], rb.strip, strip_valid[pb.uid])
                for pa, ra, _, pb, rb, _ in chunk]
        if search is not None:
            try:
                res = ST.compare_pairs(args, cv2, search=on_device, cache=crops)
                by_device[ncc["device"]] += len(chunk)
                return res
            except _DeviceFailed as exc:
                # The chunk is recomputed on the CPU, and the paper is a
                # transient: a sidecar never mixes device and CPU rows under
                # the device's stamp, so the next run scans it again.
                fallback[str(exc)[:160]] += 1
                transient["device_fallback"] += 1
            except Exception:  # noqa: BLE001 -- a pair's own failure: isolated below
                pass
        by_device["cpu"] += len(chunk)
        try:
            return ST.compare_pairs(args, cv2, cache=crops)
        except Exception:  # noqa: BLE001 -- one pair must not cost its chunk: each said
            out = []
            for a in args:
                try:
                    out.append(ST.compare_pairs([a], cv2, cache=crops)[0])
                except Exception as exc:  # noqa: BLE001 -- said in the row and counted
                    out.append(exc)
            return out

    _same_code(stamp)
    tmp = _unique_tmp(out_dir / PAIRS)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"stamp": stamp}, default=str) + "\n")
            for lo in range(0, len(compared), PAIR_CHUNK):
                chunk = compared[lo:lo + PAIR_CHUNK]
                for (pa, ra, ida, pb, rb, idb), m in zip(chunk, measure(chunk)):
                    row = {"kind": "blot_strip_pair", "tier": None, "duplication_evidence": None,
                           "verdict": None, "panels": [pa.uid, pb.uid], "region_ids": [ida, idb],
                           "regions": [{"uid": pa.uid, "box": list(ra.box), "basis": ra.basis},
                                       {"uid": pb.uid, "box": list(rb.box), "basis": rb.basis}],
                           "fig_a": pa.figure_labels, "fig_b": pb.figure_labels,
                           "figure_labels": sorted(set(pa.figure_labels) | set(pb.figure_labels)),
                           "spans_figures": set(pa.figure_labels) != set(pb.figure_labels),
                           "band_h": [ra.strip.band_h, rb.strip.band_h],
                           "lanes": [ra.strip.n_blobs, rb.strip.n_blobs]}
                    if isinstance(m, Exception):
                        row["error"] = f"{type(m).__name__}: {m}"
                        errors += 1
                    else:
                        row["match_stats"] = m
                    fh.write(json.dumps(row, default=_jsonable) + "\n")
        tmp.replace(out_dir / PAIRS)
    finally:
        tmp.unlink(missing_ok=True)
    cov["pairs"] = {"total": len(todo), "compared": len(compared),
                    "truncated": len(todo) - len(compared), "errors": errors,
                    "excluded": dict(excluded), "by_device": dict(by_device),
                    **({"fallback_reasons": dict(fallback)} if fallback else {})}
    _same_code(stamp)
    side.update(state="ran", complete=len(compared) == len(todo) and errors == 0 and not transient,
                transient_refusals=dict(transient),
                coverage=cov, parents=parent_rows, regions=region_rows,
                n_pair_rows=len(compared), pairs_file=PAIRS,
                seconds=round(time.monotonic() - t0, 2))
    atomic_write_text(out_dir / SIDECAR, json.dumps(side, indent=1, default=_jsonable))
    prune_detections(out_dir, used)
    return side


def _same_code(stamp: dict) -> None:
    if code_sha() != stamp["blot_code_sha"]:
        raise CodeChanged("blots/ changed on disk during the scan; nothing written")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def default_localize() -> Callable[[np.ndarray], Optional[dict]]:
    """CRAFT for parents the run kept no localization for, through the shared
    content-addressed cache (`TextRegionStore`), so a parent is localized
    once per engine whatever runs it."""
    from ..text_regions import PreparedImage, TextRegionStore
    store = TextRegionStore()

    def localize(bgr: np.ndarray) -> Optional[dict]:
        record, _timing = store.localize(PreparedImage.from_bgr(bgr))
        return record
    return localize


def find_panel_model(explicit: Optional[str] = None) -> tuple[Optional[Path], dict]:
    """(weights path, identity) of the installed panel model, or (None, why
    not). The identity is the weights' hash, not their path: the same model
    installed elsewhere is the same model."""
    from ..model_store import discover_panel_detector_onnx
    from ..panel_detector import weights_sha256
    path, note = discover_panel_detector_onnx(explicit or os.environ.get("METASCIENCE_PANEL_DETECTOR_ONNX"))
    if path is None:
        return None, {"state": "not_run", "reason": note or "no panel model installed"}
    from ...compute.devices import resolve
    try:
        device = resolve("panel", Path(path)).device
    except Exception as exc:  # noqa: BLE001 -- an explicit device that is unavailable: said
        return None, {"state": "not_run", "reason": f"panel device unavailable: {type(exc).__name__}: {exc}"}
    # CPU and accelerator detections are distinct identities (confidences
    # differ at 1e-4, docs/gpu-execution.md), so the device is in the stamp.
    return Path(path), {"state": "ran", "weights_sha256": weights_sha256(Path(path)), "device": device}


LEARNED_CACHE = "learned"


def cached_detector(detect: Optional[Callable[[Path], dict]], out_dir: Path,
                    model: dict, used: set) -> Optional[Callable[[Path], dict]]:
    """`detect` behind a per-paper content cache under `panels/blots/learned/`.

    MEASURED 2026-10-01 (10.1002/hup.1177, CPU): 8.1 of 9.7 s of a scan is
    panel inference, and every change to the blot code re-scans every paper,
    so without this each recalibration re-runs the model on every figure.
    The key is everything the answer depends on: the parent's bytes, the
    weights, the device, panel_detector.py and its thresholds. A failed
    inference is never cached. `used` collects the keys this scan read, so
    entries no scan uses any more are pruned (`prune_detections`)."""
    if detect is None:
        return None
    from .. import panel_detector as PD
    code = _sha_file(Path(PD.__file__))
    cache = out_dir / LEARNED_CACHE

    def run(png: Path) -> dict:
        key = _digest([_sha_file(png), model.get("weights_sha256"), model.get("device"), code,
                       PD.CONF_THRES, PD.IOU_THRES, PD.MERGE_FRAC])
        used.add(key)
        path = cache / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        seg = detect(png)
        if not seg.get("unavailable"):
            from ...atomicio import atomic_write_text
            cache.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, json.dumps({"detections": seg.get("detections") or [],
                                                "reason": seg.get("reason"),
                                                "execution": seg.get("execution")}, default=str))
        return seg
    return run


def prune_detections(out_dir: Path, used: set) -> int:
    n = 0
    for p in (out_dir / LEARNED_CACHE).glob("*.json"):
        if p.stem not in used:
            p.unlink(missing_ok=True)
            n += 1
    return n


def detector_for(path: Optional[Path]) -> Optional[Callable[[Path], dict]]:
    if path is None:
        return None
    from ..panel_detector import detect_panels_png

    def detect(png: Path) -> dict:
        return detect_panels_png(png, path)
    return detect


def panel_model(explicit: Optional[str] = None) -> tuple[Optional[Callable[[Path], dict]], dict]:
    """(detect, identity) for the installed panel model, or (None, why not)."""
    path, identity = find_panel_model(explicit)
    return detector_for(path), identity


# ---------------------------------------------------------------------------
# A corpus
# ---------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _close_worker() -> None:
    local = _WORKER.pop("local", None)
    _WORKER.clear()
    if local is not None:
        try:
            local.close()
        except Exception:  # noqa: BLE001
            pass


def _scan_worker(args: tuple) -> dict:
    """One paper, in a pool process. Every outcome is a row; an exception is
    a named row (`error`), counted by the caller, never a silent gap."""
    paper, options, model, weights, localize, force, ncc = args
    t0 = time.monotonic()
    worker_key = (weights, bool(localize), ncc.get("device", "cpu"))
    if _WORKER.get("key") != worker_key:
        _close_worker()
        import atexit
        import cv2
        cv2.setNumThreads(1)
        _WORKER["key"] = worker_key
        _WORKER["detect"] = detector_for(Path(weights) if weights else None)
        _WORKER["localize"] = default_localize() if localize else None
        _WORKER["search"], _WORKER["ncc"] = None, ncc
        if ncc.get("device", "cpu") != "cpu":
            try:
                from ...compute.blot_ncc import LocalDevice
                local = LocalDevice(ncc["device"])
                atexit.register(local.close)
                _WORKER["local"] = local
                _WORKER["search"] = local.pairs
            except Exception as exc:  # noqa: BLE001 -- this worker runs the CPU, and says so
                _WORKER["device_refused"] = f"{type(exc).__name__}: {exc}"
    paper = Path(paper)
    before = "forced" if force else is_current(paper, options, model, ncc)
    row: dict[str, Any] = {"paper": paper.name, "before": before}
    if before == "current":
        return row
    try:
        side = scan_paper(paper, options, detect=_WORKER["detect"], model=model,
                          localize=_WORKER["localize"], search=_WORKER["search"], ncc=_WORKER["ncc"],
                          device_refused=_WORKER.get("device_refused"))
    except CodeChanged as exc:
        return {**row, "outcome": "code_changed", "detail": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- a row with the error, counted
        return {**row, "outcome": "error", "detail": f"{type(exc).__name__}: {exc}"}
    if _WORKER.get("device_refused"):
        row["device_refused"] = _WORKER["device_refused"]
    row.update(outcome=side["state"], complete=side.get("complete"),
               seconds=round(time.monotonic() - t0, 1))
    if side["state"] == "not_run":
        row["code"] = side["not_run"]["code"]
    else:
        cov = side["coverage"]
        row.update(parents=cov["parents"]["scanned"], strips=cov["strips"]["n_strips"],
                   pairs=cov["pairs"]["compared"], truncated=cov["pairs"]["truncated"],
                   learned_regions_mostly_text=cov["text"].get("learned_regions_mostly_text", 0))
    return row


def corpus_papers(corpus: Path, names: Optional[set] = None) -> tuple[list[Path], list[str]]:
    """(swept paper directories, names of paper directories never swept).
    An unswept paper is COUNTED and left alone: the pass writes nothing into
    a directory the image track has not run on."""
    swept, unswept = [], []
    for d in sorted(Path(corpus).iterdir()):
        if not d.is_dir() or d.name.startswith(".") or (names is not None and d.name not in names):
            continue
        (swept if (d / "panels" / "image_track_status.json").exists() else unswept).append(d.name)
    return [Path(corpus) / n for n in swept], unswept


def run_corpus(corpus: Path, *, names: Optional[set] = None, workers: int = 1,
               options: ScanOptions = ScanOptions(), force: bool = False,
               panel_detector_onnx: Optional[str] = None, localize: bool = True,
               progress: Optional[Callable[[str], None]] = None) -> dict:
    """Scan every swept paper of `corpus` whose sidecar is not current."""
    from concurrent.futures import ProcessPoolExecutor
    from ..frozen_code import current as frozen_identity
    t0 = time.monotonic()
    papers, unswept = corpus_papers(corpus, names)
    weights, model = find_panel_model(panel_detector_onnx)
    from ...compute.devices import resolve
    ncc = ncc_identity(resolve("blot_ncc"))
    jobs = [(str(p), options, model, str(weights) if weights else None, localize, force, ncc) for p in papers]
    rows: list[dict] = []

    def note(row):
        rows.append(row)
        if progress:
            progress(" ".join(f"{k}={v}" for k, v in row.items()))
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(_scan_worker, job) for job in jobs]):
                note(future.result())
    else:
        try:
            for job in jobs:
                note(_scan_worker(job))
        finally:
            _close_worker()
    outcomes = Counter(r.get("outcome", "skipped_current") for r in rows)
    return {"corpus": str(corpus), "papers_swept": len(papers), "papers_unswept": len(unswept),
            "unswept": unswept, "before": dict(Counter(r["before"] for r in rows)),
            "outcomes": dict(outcomes),
            "not_run_codes": dict(Counter(r["code"] for r in rows if r.get("code"))),
            "incomplete": sorted(r["paper"] for r in rows if r.get("outcome") == "ran" and not r.get("complete")),
            "errors": [r for r in rows if r.get("outcome") in ("error", "code_changed")],
            "pairs": sum(r.get("pairs", 0) for r in rows), "strips": sum(r.get("strips", 0) for r in rows),
            "panel_model": model, "ncc_execution": ncc, "options": asdict(options), "text": text_policies(),
            "blot_code_sha": code_sha(), "frozen_code": frozen_identity(),
            "seconds": round(time.monotonic() - t0, 1), "rows": rows}
