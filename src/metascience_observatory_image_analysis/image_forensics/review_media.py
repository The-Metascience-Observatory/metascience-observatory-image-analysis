"""Exhibits and animations for the matches a human is actually going to look at.

A `transformed_match` is a claim about geometry: this region, rotated by so
much and rescaled by so much, is that region. That claim is very hard to check
from two stills side by side and almost trivial to check from an animation --
the rotate-and-warp act followed by a blink comparison is what made the Fig. 3
finding in `10.1007--s004010051012` legible to a person in about four seconds.

WHAT GETS AN ANIMATION (policy confirmed 2026-09-14):

  * Standing `transformed_match` groups only.
  * Rotation strictly greater than 30 degrees, or flip plus >=25 percent
    zoom in either direction. Rotation within 3 degrees of 180 is excluded
    regardless of other transformations. Partial match area is not proof of crop.
  * New detection runs generate videos before archive capture, without waiting
    for screening. The manual corpus pass still defaults to adjudicated papers.

The still exhibit has none of those gates: it is seconds to draw, so every
fired group gets one. A still that always exists beats a video that sometimes
does.

NAMED REFUSALS, as everywhere else here. A group with no artifact carries the
REASON it has none -- a crop that could not be written, a match the renderer
refused, a failure mid-render. "There is nothing to show" and "we failed to
draw it" are different facts, and a reviewer shown a blank pane cannot tell
them apart.

This module writes artifacts and a manifest. It builds NO user interface: the
review webapp is another agent's surface, and `review_manifest.json` is the
seam between them.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional

#: Below these a transform is "near-identity": the animation would show two
#: pictures sitting still. Rotation in degrees; scale as a ratio either way.
MIN_ROTATION_DEG = 3.0
MIN_SCALE_RATIO = 1.11

#: Videos per paper, strongest first by inlier count. A paper with 70 firing
#: groups would otherwise render for an hour and produce half a gigabyte that
#: nobody opens.
DEFAULT_MAX_VIDEOS = 3

AUTO_MIN_ROTATION_DEG = 30.0
AUTO_MIN_ZOOM_RATIO = 1.25
HALF_TURN_TOLERANCE_DEG = 3.0

MANIFEST_NAME = "review_manifest.json"

_ANIMATOR = Path(__file__).resolve().parents[1] / "animate_panel_match.py"


def _load_animator():
    """The renderer, loaded by path.

    `animate_panel_match.py` is a script rather than a package module, and
    `exhibit_fired_groups.py` already loads it exactly this way. One
    definition of the animation, imported twice, beats two that drift.
    """
    if not _ANIMATOR.exists():
        return None
    spec = importlib.util.spec_from_file_location(
        "animate_panel_match", _ANIMATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("animate_panel_match", module)
    spec.loader.exec_module(module)
    return module


def transform_kind(stats: dict) -> Optional[str]:
    """Which visible transform this match involves, or None if near-identity.

    A FLIP counts on its own. A mirrored copy at rotation 0 and scale 1.0
    passes any rotation-or-scale test as "nothing happened", and it is
    precisely the case a person cannot see in two stills and can see at once
    in motion.
    """
    if stats.get("flip"):
        return "flip"
    rotation = abs(float(stats.get("rotation_deg") or 0.0))
    scale = float(stats.get("scale") or 1.0)
    if rotation >= MIN_ROTATION_DEG:
        return "rotation"
    if scale >= MIN_SCALE_RATIO or (scale > 0 and 1.0 / scale >= MIN_SCALE_RATIO):
        return "zoom"
    return None


def needs_animation(group: dict) -> tuple[bool, str]:
    """(render a video?, the reason either way) for one group."""
    if group.get("duplication_evidence") is False:
        return False, ("explained by the adjudicator; an animation would "
                       "illustrate a non-finding")
    if group.get("kind") != "transformed_match":
        return False, (f"{group.get('kind')} carries no recovered transform, "
                       "so there is nothing to animate")
    stats = group.get("match_stats") or {}
    try:
        rotation = float(stats["rotation_deg"])
        if not math.isfinite(rotation):
            raise ValueError("nonfinite rotation")
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "rotation unavailable or invalid; video eligibility unmeasured"
    rotation = abs((rotation + 180.0) % 360.0 - 180.0)
    if rotation >= 180.0 - HALF_TURN_TOLERANCE_DEG:
        return False, "near-180-degree rotation excluded (within 3 degrees)"
    if rotation > AUTO_MIN_ROTATION_DEG:
        return True, "rotation greater than 30 degrees"
    try:
        scale = float(stats["scale"])
        zoom = math.isfinite(scale) and scale > 0 and max(scale, 1 / scale) >= AUTO_MIN_ZOOM_RATIO
    except (KeyError, TypeError, ValueError, OverflowError):
        zoom = False
    if stats.get("flip") is True and zoom:
        return True, "flip combined with zoom of at least 25 percent"
    return False, ("rotation must exceed 30 degrees, or a flip must accompany "
                   "zoom of at least 25 percent; flip alone and scale-only matches are excluded")


LABELS_FILE = "labels.json"


def label_overrides(review_dir: Path) -> dict[str, dict]:
    """Reviewer-supplied panel labels, by exhibit stem.

    `panels/review/labels.json`: `{"group01_transformed_match": {"a": "Fig 3I
    (MS, Duodenum)", "b": "Fig 6A (MS, Stomach)"}}`. `panel_label` can only
    say which FIGURE a panel came from -- the paper's lettering and the
    condition are not measured -- so a human who has read the caption
    supplies them here, and the exhibit and the video then say what the
    caption says (Dan, 2026-09-08, on `10.1152--ajpgi.00313.2020`). The
    file is read on every render, so a later re-render keeps the words; an
    unreadable file is reported and ignored, never a silent revert."""
    path = Path(review_dir) / LABELS_FILE
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"{path}: unreadable label overrides ignored ({exc})", file=sys.stderr)
        return {}
    return {k: v for k, v in obj.items() if isinstance(v, dict)} if isinstance(obj, dict) else {}


def _rel(path: Path, paper_dir: Path) -> str:
    """A path RELATIVE to the paper directory.

    A manifest is an artifact that travels -- to another machine, into a
    bundle, onto a Dropbox mount with a different root. The operator's home
    directory is not evidence about the paper, and the workbench's
    `/api/media` refuses an absolute path by design, so an absolute string
    here becomes a 404 with no explanation. Same defect as the
    `/mnt/c/Users/...` paths that reached archived reports.
    """
    try:
        return path.resolve().relative_to(paper_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _placements(group: dict, uid: str) -> list[dict]:
    """Where this panel sits: which PDF, which page, which figure.

    Carried so a viewer can open the PAGE beside the crop. A reviewer
    looking at two matching panels needs to see them in the figure they were
    printed in -- the caption is what the duplication contradicts.
    """
    placements = group.get("placements") or {}
    entries = (placements.get(uid) or []) if isinstance(placements, dict) \
        else placements
    out: list[dict] = []
    for placement in entries:
        if not isinstance(placement, dict):
            continue
        record = {"page": placement.get("page"),
                  "figure_label": placement.get("figure_label")}
        # WHERE on the page, and WHICH occurrence: the manifest used to keep
        # only the page, so a viewer opening it could name the page and
        # nothing else, and the identity sidecar had no key to join on.
        # Carried only when the detector recorded them -- an absent box is
        # an absent box, never an invented one.
        # `label_basis` says HOW the figure label was assigned (same-page
        # caption, a pointer on the next page, a manifest, inherited) --
        # the reviewer's first question on a cross-figure match.
        for key in ("bbox", "occurrence_id", "bbox_kind", "subfigure", "label_basis"):
            if placement.get(key) is not None:
                record[key] = placement[key]
        if record not in out:
            out.append(record)
    return out


def _plain_pair(a, b, label_a: str, label_b: str, note: str,
                out_path: Path) -> Path:
    """Unboxed colour panels; the manifest carries the unverified-fit reason."""
    import cv2
    import numpy as np
    margin, gap = 12, 18
    height = max(a.shape[0], b.shape[0])
    width = a.shape[1] + b.shape[1] + 2 * margin + gap
    canvas = np.full((height + 2 * margin, width, 3), 250, np.uint8)

    def _bgr(img):
        return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for img, x0 in ((_bgr(a), margin), (_bgr(b), margin + a.shape[1] + gap)):
        canvas[margin:margin + img.shape[0], x0:x0 + img.shape[1]] = img
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def panel_label(group: dict, uid: str, n_sibling_segments: int = 0) -> str:
    """A label a person can find in the paper, instead of `xref131-seg7`.

    Built from the FIGURE the placement records, which is the paper's own
    label and therefore checkable, plus our sub-panel index when the panel is
    a montage crop.

    THE SUB-PANEL INDEX IS OURS, NOT THE PAPER'S, and the label says so. Our
    segmentation numbers crops in row-major order over the gutters we found;
    the paper letters its panels however it likes, often skipping our reading
    order entirely. Rendering `-seg7` as "sub-panel g" would put a claim about
    the paper's lettering into the reviewer's hands that nothing measured --
    they would go looking for a panel g that may not exist, or may be
    elsewhere. So the figure is asserted and the index is attributed.
    """
    pid = uid.split(":", 1)[-1]
    places = _placements(group, uid)
    figures = [p["figure_label"] for p in places if p.get("figure_label")]
    pages = [p["page"] for p in places if p.get("page")]
    where = figures[0] if figures else None
    if where is None and pages:
        where = f"page {pages[0]}"
    seg = None
    if "-seg" in pid:
        tail = pid.rsplit("-seg", 1)[-1]
        if tail.isdigit():
            seg = int(tail)
    if where is None:
        return pid
    if seg is None:
        return where
    # NO "of N": the only count available is how many crops were written to
    # disk, which is the ones somebody reviewed, not how many the figure has.
    # It read "sub-panel 5 of 2". A wrong denominator is worse than none.
    #
    # And no xref inline: it doubled the length of every caption and pushed
    # the header off the panel. The uid stays in the manifest for anyone who
    # needs to trace it.
    return f"{where} \u00b7 sub-panel {seg}"


#: Thirds, so a position reads the way a caption writes one.
def _third(lo: float, hi: float, names: tuple[str, str, str]) -> str:
    mid = (lo + hi) / 2.0
    return names[0] if mid < 0.34 else names[1] if mid < 0.67 else names[2]


def video_figure_label(label: str) -> str:
    """Video labels name the figure, never an inferred crop index or subletter."""
    import re
    match = re.search(r"\b(?:Figure|Fig\.?)\s+([A-Za-z]?\d+(?:[.\-]\d+)*)", label, re.I)
    return f"From Figure {match.group(1)}" if match else ""


@lru_cache(maxsize=64)
def _cached_panel_records(index_path: str, mtime_ns: int, size: int) -> tuple[dict, ...]:
    idx = json.loads(Path(index_path).read_text(encoding="utf-8"))
    panels = idx.get("panels")
    if not isinstance(panels, list):
        raise KeyError("panels")
    return tuple(panels)


def _load_panel_records(panels_dir: Path) -> tuple[dict, ...]:
    path = Path(panels_dir) / "panel_index.json"
    st = path.stat()
    return _cached_panel_records(str(path.resolve()), st.st_mtime_ns, st.st_size)


def panel_position(panels_dir: Path, uid: str) -> Optional[dict]:
    """WHERE this crop sits inside its parent figure, in words a caption uses.

    THIS IS THE BRIDGE BETWEEN TWO COORDINATE SYSTEMS, and its absence was a
    measured false positive. A caption speaks in the paper's terms -- "Higher-
    magnification images ... are shown (F, left)". The prompt speaks in ours
    -- "xref117-seg8". With no way to know whether seg8 IS panel F, an
    adjudicator cannot confirm the pairing without asserting something nobody
    supplied, and on `10.1016--j.neuron.2010.10.020` it correctly refused and
    returned `unexplained` while quoting the very sentence that explained the
    match.

    So: the crop's box as a fraction of its parent, and a plain-English
    position ("bottom-left"), which is the vocabulary captions actually use.
    That makes the pairing CHECKABLE rather than unknowable -- the model can
    put "this crop is the bottom-left of Figure 7" beside "(F, left)" and
    decide for itself.

    Returns None for a panel that is not a crop; a whole-stream panel has no
    position within anything, and inventing one would be a claim.
    """
    pid = uid.split(":", 1)[-1]
    if "-seg" not in pid:
        return None
    try:
        records = _load_panel_records(panels_dir)
    except (OSError, ValueError, KeyError):
        return None
    rec = next((r for r in records if r.get("panel_id") == pid), None)
    if not rec or not rec.get("crop_box"):
        return None
    parent_id = rec.get("parent_panel_id")

    # The parent's extent, taken from the siblings' boxes rather than by
    # decoding the parent PNG: the crops tile it, so their union IS it, and
    # this needs no image read.
    boxes = [r["crop_box"] for r in records
             if r.get("parent_panel_id") == parent_id and r.get("crop_box")]
    if not boxes:
        return None
    height = max(b[2] for b in boxes)
    width = max(b[3] for b in boxes)
    if height <= 0 or width <= 0:
        return None
    r0, c0, r1, c1 = (float(v) for v in rec["crop_box"])
    y0, y1 = r0 / height, r1 / height
    x0, x1 = c0 / width, c1 / width
    vertical = _third(y0, y1, ("top", "middle", "bottom"))
    horizontal = _third(x0, x1, ("left", "centre", "right"))
    where = (f"{vertical}-{horizontal}" if vertical != "middle"
             or horizontal != "centre" else "centre")
    return {
        "parent": parent_id,
        "where_in_figure": where,
        "box_frac": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
        "n_sub_panels": len(boxes),
    }


def _panel_png(panels_dir: Path, uid: str) -> Optional[Path]:
    """The PNG for a panel uid, by the harvest's own record first.

    `panel_index.json` carries `image_path` for every panel, and it is the
    only place a whole-figure PMC render (`panels/pmc/pmc_<file>.png`, uid
    `pmc_figures:pmc:<file>`) is named: composing `panels/<pid>.png` from the
    uid missed every one of them, so the judge was told those images were
    NOT AVAILABLE and returned `insufficient_evidence` on 11 XML-only groups
    (measured 2026-09-02). The composed path stays as the fallback.
    """
    try:
        panels = _load_panel_records(panels_dir)
        for rec in panels:
            if rec.get("uid") == uid and rec.get("crop_box") and not rec.get("image_path"):
                target = _crop_target(panels_dir, rec, list(panels))
                if target is not None:
                    return target if target.is_file() else None
                break  # parent unrecorded: the composed path below decides
            if rec.get("uid") == uid and rec.get("image_path"):
                # `hires_pixels`: the tiers compared the substitute, so the
                # exhibit shows the substitute (whole-stream panels; a crop
                # is still cut from the stream PNG by `materialise_crops`).
                ps = rec.get("pixel_source") or {}
                if ps.get("path") and Path(ps["path"]).is_file() and not rec.get("crop_box"):
                    return Path(ps["path"])
                cand = Path(rec["image_path"])
                if not cand.is_absolute():
                    cand = panels_dir.parent / cand
                # Prefer the local copy, retaining the document-scoped suffix.
                # A basename alone collides across supplementary PDFs (xref14).
                parts = cand.parts
                offsets = [i for i, part in enumerate(parts) if part == "panels"]
                moved = (panels_dir.joinpath(*parts[offsets[-1] + 1:])
                         if offsets else cand)
                if moved.is_file() and moved.resolve().is_relative_to(panels_dir.resolve()):
                    if cand.is_file() and cand.resolve() != moved.resolve():
                        from .evidence import file_hash
                        if file_hash(cand) != file_hash(moved):
                            raise RuntimeError(f"Local panel differs from recorded producer image: {uid}")
                    return moved
                if cand.is_file():
                    return cand
                return None
    except (OSError, ValueError, KeyError):
        pass  # no index, or an unreadable one: the composed path below decides
    pid = uid.split(":", 1)[-1]
    direct = panels_dir / f"{pid}.png"
    if direct.exists():
        return direct
    # No recursive basename fallback: another document's xref is not evidence.
    return None


def _local_panel_path(panels_dir: Path, image_path: str) -> Path:
    """A recorded panel PNG relocated under this `panels/`, keeping its subdir.

    Harvest records carry the absolute path of the isolated work directory,
    which is gone once the run is archived; `si_<stem>/` is what tells two
    documents' `xref28.png` apart.
    """
    cand = Path(image_path)
    if not cand.is_absolute():
        cand = panels_dir.parent / cand
    offsets = [i for i, part in enumerate(cand.parts) if part == "panels"]
    return panels_dir.joinpath(*cand.parts[offsets[-1] + 1:]) if offsets else cand


def _crop_parent(rec: dict, records: list) -> dict:
    """The parent record of a crop, in the crop's OWN document.

    `parent_panel_id` is an xref number and a supplement PDF has its own
    `xref28`; resolving by panel id alone cut main-text crops out of the
    supplement's figure (10.7150--thno.46883, 2026-09-26).
    """
    parent_uid = f"{rec.get('doc')}:{rec.get('parent_panel_id')}"
    return next((r for r in records if r.get("uid") == parent_uid), {})


def _crop_target(panels_dir: Path, rec: dict, records: list) -> Optional[Path]:
    """Where a crop's PNG lives: beside its parent's PNG.

    Main-document crops keep `panels/<pid>.png`; a supplement's crops go in
    its `si_<stem>/` directory, so the two never share a file name.
    """
    parent = _crop_parent(rec, records)
    if not parent.get("image_path") or not rec.get("panel_id"):
        return None
    return _local_panel_path(panels_dir, parent["image_path"]).parent / f"{rec['panel_id']}.png"


def materialise_crops(paper_dir, uids=None) -> dict:
    """Write a PNG for each `crop_segment` panel, cut from ITS document's parent.

    Replaces `image_analysis.materialise_crops` for every caller: that one
    keys records by bare `panel_id`, so when a supplement PDF has a stream
    with the same xref number the supplement's parent wins -- the reviewer is
    shown the wrong pixels, or nothing when the box does not fit (6 of 634
    papers, 366 crops, in jun_ren_rw20260922). It is left in place because
    `image_analysis.py` is in the detector fingerprint and no detector answer
    depends on it. An existing PNG is re-cut and rewritten when its pixels
    differ, so a crop written by the old resolver is repaired on next use.

    Returns `{"written": [...], "failed": [{"panel_id", "reason"}]}`; a crop
    that cannot be written is named, never silently absent.
    """
    paper_dir = Path(paper_dir)
    panels_dir = paper_dir / "panels"
    index_path = panels_dir / "panel_index.json"
    written: list[str] = []
    failed: list[dict] = []
    try:
        records = json.loads(index_path.read_text(encoding="utf-8"))["panels"]
    except (OSError, ValueError, KeyError) as exc:
        return {"written": [], "failed": [{
            "panel_id": "*", "reason": (
                f"the panel index at {index_path} could not be read "
                f"({type(exc).__name__}); no crop could be written")}]}
    try:
        import cv2
        import numpy as np
    except ImportError:
        return {"written": [], "failed": [{
            "panel_id": "*", "reason": "OpenCV is absent, so no crop could be written"}]}
    wanted = None if uids is None else set(uids)
    wanted_bare = None if uids is None else {u for u in uids if ":" not in u}
    for rec in records:
        pid = rec.get("panel_id")
        if not pid or rec.get("image_path") or not rec.get("crop_box"):
            continue
        if wanted is not None and rec.get("uid") not in wanted and pid not in wanted_bare:
            continue
        box, parent = rec.get("crop_box"), _crop_parent(rec, records)
        if len(box) != 4 or not parent.get("image_path"):
            failed.append({"panel_id": pid, "reason": (
                f"no parent {rec.get('parent_panel_id')!r} recorded in "
                f"{rec.get('doc')!r}, so its pixels cannot be reconstructed")})
            continue
        parent_path = _local_panel_path(panels_dir, parent["image_path"])
        image = cv2.imread(str(parent_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            failed.append({"panel_id": pid, "reason": (
                f"the parent panel {parent['uid']} could not be read from {parent_path}")})
            continue
        r0, c0, r1, c1 = (int(v) for v in box)
        h, w = image.shape[:2]
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            failed.append({"panel_id": pid, "reason": (
                f"crop_box {box} does not fit the parent's {w}x{h} pixels")})
            continue
        crop = image[r0:r1, c0:c1]
        out = parent_path.parent / f"{pid}.png"
        if out.exists():
            existing = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
            if existing is not None and existing.shape == crop.shape and np.array_equal(existing, crop):
                written.append(str(out))
                continue
        if not cv2.imwrite(str(out), crop):
            failed.append({"panel_id": pid, "reason": f"the crop could not be written to {out}"})
            continue
        written.append(str(out))
    return {"written": written, "failed": failed}


def _write_clone_overlay(panel_png: Path, regions, out: Path) -> Path:
    """The copy-move red/green overlay for one panel, as a PNG on disk."""
    import numpy as np
    from PIL import Image
    from .copy_move_adjudicate import overlay_png_bytes
    with Image.open(panel_png) as image:
        pixels = np.array(image.convert("RGB"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(overlay_png_bytes(pixels, regions))
    return out


def _clone_overlay_job(job):
    """Separate processes keep PyMuPDF out of concurrent threads."""
    index, png, regions, out = job
    try:
        _write_clone_overlay(Path(png), regions, Path(out))
        return index, None
    except Exception as exc:
        return index, f"{type(exc).__name__}: {exc}"


def _parallel_clone_overlays(paper_dir, groups, review_dir):
    """Render independent clone PNGs under the shared CPU/memory budget."""
    import multiprocessing
    import time
    from concurrent.futures import ProcessPoolExecutor
    from .image_resources import stage_slots
    from .within_parallel import PaperProgress, resolve_workers, _init_limits, _map_tasks

    jobs = []
    png_cache = {}
    for i, group in enumerate(groups):
        uids = group.get("panels") or []
        if group.get("kind") != "intra_panel_clone" or len(uids) != 1:
            continue
        if uids[0] not in png_cache:
            png_cache[uids[0]] = _panel_png(paper_dir / "panels", uids[0])
            if png_cache[uids[0]] is None and "-seg" in uids[0]:
                try:
                    materialise_crops(paper_dir, [uids[0]])
                    png_cache[uids[0]] = _panel_png(paper_dir / "panels", uids[0])
                except Exception:
                    # Preserve the existing per-entry refusal/retry behavior.
                    pass
        png = png_cache[uids[0]]
        # Unavailable segments keep the existing materialization/refusal path.
        if png is not None:
            jobs.append((i, str(png), (group.get("match_stats") or {}).get("regions"),
                         str(review_dir / f"group{i + 1:02d}_clone_overlay.png")))
    if len(jobs) < 8:
        return set()
    requested = min(len(jobs), resolve_workers(stage="render"))
    progress = PaperProgress(review_dir / "render_progress.json", requested)
    done = set()
    started = time.monotonic()
    with stage_slots(requested, 768 * 1024**2) as workers:
        progress.update("clone_overlays", 0, len(jobs), workers, started)
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_limits) as pool:
            # map() eagerly queues the entire candidate inventory on Python
            # versions before 3.14. Share the bounded, killable task dispatcher.
            results = _map_tasks(jobs, _clone_overlay_job, workers=workers,
                                 initializer=None, initargs=(), stage="clone_overlays",
                                 progress=progress, weights=[1] * len(jobs), executor=pool)
            done.update(index for index, error in results if error is None)
        progress.update("clone_overlays", len(jobs), len(jobs), workers, started, "completed")
    progress.finish()
    return done


def _match_from_stats(animator, stats: dict, a, b, block):
    """The animator's `Match`, built from the fit the DETECTOR recorded.

    `estimate_match` re-derived the geometry from the two PNGs -- at half the
    detector's keypoint budget -- and refused pairs the detector had matched,
    so the real finding shipped with "the geometric fit was NOT verified"
    written across it. The affine is in `match_stats`; nothing should be
    re-deriving it. Returns None when there is no usable affine, and the
    caller falls back to re-estimation.
    """
    import numpy as np
    try:
        M = np.asarray(stats.get("affine"), np.float64).reshape(2, 3)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(M).all():
        return None
    import cv2
    flip = bool(stats.get("flip"))
    if flip:
        # The detector matched a against fliplr(b) and stored M in THAT
        # frame (`image_analysis._tier4_transformed` feeds `_match_once`
        # `np.fliplr(gb)`; nothing composes the mirror back -- measured by
        # -d5 on three real flip groups: r of warp(a, M) against b is
        # -0.34 / +0.39 / -0.01, against fliplr(b) +0.58 / +0.89 / +0.69).
        # Compose the mirror here so everything downstream -- the thin
        # outline, the overlap r, the box on B -- is in B's OWN frame.
        wb = float(b.shape[1])
        F3 = np.array([[-1.0, 0.0, wb - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        M3 = np.vstack([M, [0.0, 0.0, 1.0]])
        M = (F3 @ M3)[:2]
    n_inl = int(stats.get("n_inliers") or 0)
    ratio = stats.get("inlier_ratio")
    n_ratio = int(round(n_inl / ratio)) if isinstance(ratio, (int, float)) and ratio > 0 else n_inl
    # Pearson on the overlap: the control block already has it; else measure
    # it the way `estimate_match` did, so the caption never prints a blank.
    r = block.get("overlap_r") if isinstance(block, dict) else None
    cover = block.get("n_overlap_px") if isinstance(block, dict) else None
    if not isinstance(r, (int, float)):
        warped = cv2.warpAffine(a, M, (b.shape[1], b.shape[0]))
        ones = cv2.warpAffine(np.ones(a.shape, np.uint8), M, (b.shape[1], b.shape[0])) > 0
        r = (float(np.corrcoef(warped[ones].astype(np.float64),
                               b[ones].astype(np.float64))[0, 1]) if ones.sum() > 1 else 0.0)
        cover = int(ones.sum())
    overlap_frac = (cover / float(b.size)) if isinstance(cover, (int, float)) and b.size else 0.0

    def _corners(box, mirror_w=None):
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            return None
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
        if mirror_w is not None:            # a box recorded in the mirrored frame
            # POINT convention: fliplr maps column i to wb-1-i, so a point
            # mirrors as wb-1-x. `match_control` mirrors BOX EDGES as wb-x (a
            # half-open [x0, x1) becomes [wb-x1, wb-x0)). Both are right for
            # their object; compared side by side they differ by exactly one
            # pixel at each edge, and that is the convention, not a defect.
            pts[:, 0] = mirror_w - 1.0 - pts[:, 0]
        return pts

    import math
    return animator.Match(
        M=M, n_inliers=n_inl, n_ratio_matches=max(n_ratio, n_inl),
        flip=flip,
        rotation_deg=float(stats.get("rotation_deg")
                           if isinstance(stats.get("rotation_deg"), (int, float))
                           else math.degrees(math.atan2(M[1, 0], M[0, 0]))),
        scale=float(stats.get("scale") if isinstance(stats.get("scale"), (int, float))
                    else math.hypot(M[0, 0], M[1, 0])),
        pearson_r=float(r), overlap_frac=float(overlap_frac),
        src_pts=_corners(stats.get("inlier_box_a")),
        dst_pts=_corners(stats.get("inlier_box_b"),
                         mirror_w=float(b.shape[1]) if flip else None))


def _measure_in_the_right_frame(measure, a, b, stats: dict):
    """Call `match_control.measure_control` with the recorded fit -- and with
    `flip` when the measurer can take it. The recorded affine of a mirrored
    match lives in B's FLIPPED frame; a measurer that does not know that
    would read every real mirrored duplication as a lookalike and demote
    the one class triage scores +2 for. So a flipped group is measured only
    by a measurer whose signature has `flip`, and is otherwise left
    `not_measured` -- absent, never wrong."""
    import inspect
    flip = bool(stats.get("flip"))
    kwargs = {"inlier_box_b": stats.get("inlier_box_b")}
    try:
        takes_flip = "flip" in inspect.signature(measure).parameters
    except (TypeError, ValueError):
        takes_flip = False
    if flip and not takes_flip:
        return None
    if takes_flip:
        kwargs["flip"] = flip
    from .text_regions import support_eligibility, TextExclusionIncomplete
    try:
        if 'valid_a' in inspect.signature(measure).parameters:
            kwargs['valid_a'] = support_eligibility(stats, 'match_control', 'a').valid()
            kwargs['valid_b'] = support_eligibility(stats, 'match_control', 'b').valid()
        return measure(a, b, stats.get("affine"), **kwargs)
    except TextExclusionIncomplete as exc:
        from .match_control import _blank
        return _blank(f'text eligibility incomplete: {exc}')


def _prune_stale_exhibits(review_dir: Path, paper_dir: Path,
                          entries: list[dict]) -> list[str]:
    """Unlink every `group*.png` in the review directory that the manifest
    being written does not reference.

    `retain._drop_stale` removes the old MANIFEST before a new answer is
    written, but the exhibits it named stayed on disk under the same
    `groupNN_` prefix, and a later run's group 1 is a different pair of
    panels than the last run's. Measured 2026-09-14 on a 10-paper sample of
    `internal collection`: 5 of 32 exhibit PNGs were from a run two sweeps
    old, and one of them (`10.1128--mspheredirect.00585-17`, a gutter-run
    `group01_transformed_match.png` beside the current run's
    `group01_unverified.png`) had a reader judging two line graphs when the
    current finding was a pair of western blots. Anything that reads
    exhibits by glob rather than by manifest sees that. Videos are left
    alone: they are minutes to render and `_video_records` carries them
    forward deliberately. Returns the relative paths removed, so the
    manifest records what was there.
    """
    keep = {e.get("exhibit_png") for e in entries} | {e.get("video_mp4") for e in entries}
    removed: list[str] = []
    for png in sorted(review_dir.glob("group*.png")):
        rel = _rel(png, paper_dir)
        if rel in keep:
            continue
        try:
            png.unlink()
            removed.append(rel)
        except OSError:
            pass
    return removed


def _previous_controls(review_dir: Path) -> dict:
    """`{tuple(panels): control block}` from the manifest already on disk,
    so a re-render carries a block forward unless the code that made it has
    moved (`code_sha`)."""
    try:
        man = json.loads((review_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for e in (man.get("groups") or []) if isinstance(man, dict) else []:
        if isinstance(e, dict):
            blk = (e.get("measurements") or {}).get("control")
            if isinstance(blk, dict) and e.get("panels"):
                out[tuple(e["panels"])] = blk
    return out


def box_footer(block) -> str:
    """What a summary image's boxes do and do not establish, in each of the
    three control states. The box is the inlier hull -- a true statement
    about keypoint geometry in every state -- so it is never removed; what
    changes is the sentence beside it."""
    from .match_control import control_sentence, gate_state
    state = gate_state(block)
    if state == "not_measured":
        return ("Boxes mark where the detector's keypoints agreed geometrically; "
                "this pair has not been compared against an unaligned control.")
    if state == "passed":
        return control_sentence(block)
    return (control_sentence(block) + " The box marks keypoint agreement, "
            "not a duplication.")


def _standing_groups(result: dict) -> list[tuple[int, dict]]:
    """`(index in duplicate_groups, group)` for every group that is still a
    finding. ONE function, because two enumerations of this list disagreed:
    the manifest writer numbered its filenames over the FILTERED list while
    `video_todo` enumerated the unfiltered one, so on any paper where a
    cleared group preceded a standing one the render pass hunted for
    `groupNN_*.mp4` names that were never written."""
    return [(i, g) for i, g in enumerate(result.get("duplicate_groups") or [])
            if isinstance(g, dict) and g.get("duplication_evidence") is not False]


#: Characters a DOI may carry that a filename, a URL or a Windows path may
#: not. `/` is already `--` by the time `doi_dirname` is done.
_VIDEO_NAME_BAD = re.compile(r'[<>:"/\\|?*\s]+')


def video_slug(paper_dir: str | Path, doi: str = "") -> str:
    """The DOI as a filename prefix: lowercased, `/` -> `--` (the same
    convention as the paper directory, `paper_ids.doi_dirname`), and any
    character a filesystem or URL objects to replaced by `_`.

    Dan, 2026-09-08: a video called `group01_transformed_match.mp4` says
    nothing about which paper it came from once it leaves its directory --
    downloaded from the workbench, attached to a PubPeer comment, or
    listed among ten others. The DOI is the paper's name; put it in the
    file's. Falls back to the directory name when no DOI is known, which
    on every corpus here IS the DOI slug."""
    paper_dir = Path(paper_dir)
    from ..paper_ids import doi_dirname
    d = str(doi or "").strip()
    if not d:
        try:
            from ..paper_metadata import doi_of
            d = str(doi_of(paper_dir) or "")
        except Exception:  # noqa: BLE001 -- a name, not a finding
            d = ""
    slug = doi_dirname(d) if d else paper_dir.name
    return _VIDEO_NAME_BAD.sub("_", slug).strip("_") or paper_dir.name


def video_paths(review_dir: Path, slug: str, stem: str) -> tuple[Path, Path]:
    """`(named, legacy)`: the DOI-prefixed file this writer produces, and the
    bare `groupNN_<kind>.mp4` every render before 2026-09-08 produced. A
    reader accepts either so an existing video is neither orphaned nor
    re-rendered; a writer only ever produces the first."""
    return review_dir / f"{slug}_{stem}.mp4", review_dir / f"{stem}.mp4"


def render_after_detection(paper_dir: Path, result: dict) -> dict:
    """Render new-run exhibits before archive capture; failures never erase detection.

    Static exhibits only. Dan, 2026-09-30: videos are no longer rendered
    automatically for new detections. An existing video is still re-attached
    by `render_review_media`; `image-render-videos` and the workbench's
    Generate video action remain the explicit ways to make one."""
    try:
        manifest = render_review_media(paper_dir, result, render_videos=False)
        errors = [manifest["error"]] if manifest.get("error") else []
        out = {"status": "incomplete" if errors else "completed",
               "n_exhibits": manifest.get("n_exhibits", 0),
               "n_videos": manifest.get("n_videos", 0),
               "errors": errors}
    except Exception as exc:  # noqa: BLE001 -- packaging must preserve detection
        out = {"status": "failed", "errors": [f"{type(exc).__name__}: {exc}"]}
    # The figure-vs-raw-file label check (raw_deposit.py): an annotation for
    # the reviewer, sealed with the run. Its failure is named, never fatal.
    try:
        from .raw_deposit import scan as _raw_deposit_scan
        out["raw_deposit_labels"] = _raw_deposit_scan(paper_dir, result)
    except Exception as exc:  # noqa: BLE001
        out["raw_deposit_labels"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    return out


def render_review_media(paper_dir: str | Path, result: dict,
                        render_videos: bool = False,
                        max_videos: int = DEFAULT_MAX_VIDEOS,
                        title: str = "", doi: str = "",
                        repair_existing: bool = False) -> dict:
    """Draw the exhibits (and optionally the animations) for one paper.

    Returns the manifest dict, also written to
    `panels/review/review_manifest.json`. EVERY fired group appears in it,
    with either an artifact path or the reason it has none.
    """
    import time
    render_started = time.monotonic()
    paper_dir = Path(paper_dir)
    panels_dir = paper_dir / "panels"
    review_dir = panels_dir / "review"
    standing = _standing_groups(result)
    groups = [g for _orig, g in standing]

    animator = _load_animator()
    if render_videos:
        from ..paper_metadata import record_for_run
        record_for_run(paper_dir)
    card = title_card_args(paper_dir, doi=doi) if render_videos else None
    slug = video_slug(paper_dir, doi)
    previous = _video_records(paper_dir)
    overrides = label_overrides(paper_dir / "panels" / "review")
    entries: list[dict] = []
    # Strongest first, so a per-paper cap spends its budget on the groups a
    # reviewer would have opened anyway.
    order = sorted(
        range(len(groups)),
        key=lambda i: -((groups[i].get("match_stats") or {}).get(
            "n_inliers") or 0))
    videos_left = max_videos if render_videos else 0

    try:
        review_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"paper_id": result.get("paper_id", paper_dir.name),
                "error": f"review directory unusable: {exc}", "groups": []}
    prev_controls = _previous_controls(review_dir)
    rendered_clones = _parallel_clone_overlays(paper_dir, groups, review_dir)
    from .channel_overlay import describe as _overlay_describe
    from .match_control import (
        code_sha as _mc_code_sha, control_sentence as _control_sentence,
        gate_state as _gate_state, measure_control as _measure_control,
    )

    for rank, i in enumerate(order):
        group = groups[i]
        stats = group.get("match_stats") or {}
        uids = list(group.get("panels", []))
        entry: dict[str, Any] = {
            # TWO NUMBERINGS, both 1-based, deliberately kept. `group_index`
            # counts STANDING groups and is what every artifact filename
            # carries (`groupNN_*.png`); renaming those would orphan every
            # exhibit and video on disk. `findings_index` is the position in
            # `duplicate_groups`, i.e. the N of `IMGDUP-N` as `image_review`
            # numbers items -- the join key the feed needs. Until 2026-09-08
            # the feed joined on `group_index`, so on a paper whose first
            # group had been cleared, the cleared group was handed the real
            # finding's exhibit and the real finding showed none.
            "group_index": i + 1,
            "findings_index": standing[i][0] + 1,
            "kind": group.get("kind"),
            "panels": uids,
            # Human-locatable names for the workbench and the exhibit: the
            # paper's figure, plus our sub-panel index attributed as ours.
            "panel_labels": {u: panel_label(group, u) for u in uids},
            "panel_positions": {u: panel_position(panels_dir, u) for u in uids},
            # Where each panel was PRINTED, so a viewer can open the PDF page
            # beside the crop: the caption is what a duplication contradicts,
            # and a crop with no page is a picture with no claim attached.
            "placements": {u: _placements(group, u) for u in uids},
            # `hires_pixels`: which pixels the tier actually compared. When a
            # panel was matched on a publisher/PMC rendition the exhibit is
            # rendered from that file and this says so, with both sizes.
            "pixel_sources": group.get("pixel_sources"),
            "pixel_source_note": group.get("pixel_source_note"),
            "figure_labels": group.get("figure_labels") or [],
            "spans_figures": group.get("spans_figures"),
            "sentence": group.get("sentence"),
            "measurements": {k: stats.get(k) for k in (
                "n_inliers", "inlier_ratio", "grain_residual_r",
                "matched_frac", "rotation_deg", "scale", "flip",
                "coverage_frac", "same_registration",
                # The chrome-masked second opinion: the same match re-run with
                # tick labels, panel letters, scale bars and instrument
                # footers withheld. A ratio near 0 means the match was made of
                # FURNITURE -- measured 0.0 across every group of the TEM
                # instrument-overlay cluster, against 0.458 and 0.564 for the
                # two real duplications in `10.1007--s004010051012` Fig. 3.
                # A reviewer opening an exhibit needs this on the page.
                "n_inliers_masked", "content_match_ratio") if k in stats},
            "severity_before_quarantine": group.get(
                "severity_before_quarantine"),
            "adjudication": group.get("adjudication"),
            "exhibit_png": None,
            # True only once a box was drawn from verified geometry. It used
            # to default True and flip only inside the refusal branch, so a
            # missing PNG said "verified" beside no exhibit at all.
            "exhibit_verified": False,
            # passed | failed | not_measured -- the unaligned control's word.
            "exhibit_gate": "not_measured",
            "video_mp4": None,
        }
        want_video, why = needs_animation(group)
        entry["transform"] = transform_kind(stats)
        entry["video_reason"] = why

        def bail(reason: str) -> dict:
            # One cause, stated in BOTH places. Leaving `video_reason` as
            # "rotation transform" while the exhibit says the PNG is missing
            # tells a reviewer the video was a judgement call when in fact
            # nothing could be drawn at all.
            entry["exhibit_reason"] = reason
            entry["video_reason"] = reason
            return entry

        # An intra-panel clone is ONE panel with two boxed regions; its
        # exhibit is the detector's own red/green overlay, which needs no
        # animator. Checked before the animator gate for that reason.
        if group.get("kind") == "intra_panel_clone" and len(uids) == 1:
            png = _panel_png(panels_dir, uids[0])
            if png is None and "-seg" in uids[0]:
                # A crop_segment has no PNG until one is written; the tier
                # fires on segments as often as on whole panels.
                try:
                    materialise_crops(paper_dir, [uids[0]])
                    png = _panel_png(panels_dir, uids[0])
                except Exception:  # noqa: BLE001 -- named below
                    png = None
            if png is None:
                entries.append(bail(
                    f"panel {uids[0]} has no PNG on disk, so the clone "
                    "overlay could not be drawn"))
                continue
            try:
                out = review_dir / f"group{i + 1:02d}_clone_overlay.png"
                if i not in rendered_clones:
                    _write_clone_overlay(png, stats.get("regions"), out)
            except Exception as exc:  # noqa: BLE001 -- named on the entry
                entries.append(bail(
                    f"clone overlay could not be drawn "
                    f"({type(exc).__name__}: {exc})"))
                continue
            entry["exhibit_png"] = _rel(out, paper_dir)
            entry["exhibit_reason"] = (
                "red = region A, green = region B; copying direction is unknown. The "
                "detector proposed them inside this one panel")
            entry["video_reason"] = "a within-panel clone has no pair to animate"
            entries.append(entry)
            continue
        if animator is None:
            entries.append(bail(
                f"the renderer at {_ANIMATOR} is not present, so NOTHING was "
                "drawn for this group"))
            continue
        if len(uids) < 2:
            entries.append(bail(
                "this group names a single panel (one stream placed twice), "
                "so there is no pair to draw"))
            continue

        pa, pb = (_panel_png(panels_dir, uids[0]),
                  _panel_png(panels_dir, uids[1]))
        if pa is None or pb is None:
            # A crop_segment has no PNG until one is WRITTEN, and on a fresh
            # run the crops are materialised after this renderer has already
            # walked the groups -- so the pair branch asked for files that
            # were still 1.3 seconds in the future. The clone branch above has
            # always cut its own crop for this reason; the pair branch never
            # did, and the only symptom was a per-group reason string.
            #
            # MEASURED 2026-09-15 on `internal collection`: 16,367 of 18,073
            # groups (90.6%) recorded "no PNG on disk" while every named file
            # was present in `panels/` -- written by the harvest a second or
            # two after the manifest. 66 of the 68 groups eligible for a video
            # were lost the same way. Whether a paper's exhibits rendered at
            # all came down to which side of that second it landed on.
            try:
                materialise_crops(paper_dir, [u for u in uids[:2] if "-seg" in u])
            except Exception as exc:  # noqa: BLE001 -- preserve why materialisation failed
                entry["materialisation_error"] = f"{type(exc).__name__}: {exc}"
            pa, pb = (_panel_png(panels_dir, uids[0]),
                      _panel_png(panels_dir, uids[1]))
        if pa is None or pb is None:
            missing = uids[0] if pa is None else uids[1]
            entries.append(bail(
                f"no PNG on disk for panel {missing}, and it could not be cut "
                "from its parent stream either. This group was NOT shown to "
                "anyone -- it is undrawn, not clean."))
            continue

        import cv2
        # Grey for the geometry (SIFT and the grain residual are luminance
        # measures), colour for the DISPLAY. Showing the grey version threw
        # away the difference between a green channel and a red one, which is
        # a whole false-positive class a reviewer can see at a glance.
        a = cv2.imread(str(pa), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(pb), cv2.IMREAD_GRAYSCALE)
        a_col = cv2.imread(str(pa), cv2.IMREAD_COLOR)
        b_col = cv2.imread(str(pb), cv2.IMREAD_COLOR)
        if a is None or b is None:
            entries.append(bail("a panel PNG on disk could not be decoded"))
            continue

        # THE CONTROL: the same two panels unaligned, beside the aligned r.
        # Measured HERE, on the panels this loop already decoded, and kept in
        # the manifest -- not in the findings file, which `adjudicate.combine`
        # rebuilds from the pristine copy on every pass. A block from the
        # previous manifest is carried forward unless `match_control` itself
        # has changed since it was measured.
        block = None
        if stats.get("affine") is not None:
            prev = prev_controls.get(tuple(uids))
            from .text_regions import policy as text_policy
            if (text_policy('match_control') != 'enforce' and isinstance(prev, dict)
                    and prev.get("code_sha") == _mc_code_sha()):
                block = prev
            else:
                block = _measure_in_the_right_frame(
                    _measure_control, a, b, stats)
            if block is not None:
                entry["measurements"]["control"] = block
                entry["exhibit_gate"] = _gate_state(block)

        # THE GEOMETRY comes from the detector's recorded fit. Re-estimation
        # is the fallback for a group that recorded none.
        match = _match_from_stats(animator, stats, a, b, block)
        geometry = "the detector's recorded fit"
        refusal = None
        if match is None:
            geometry = "a fit re-estimated from the PNGs (no affine was recorded)"
            try:
                match = animator.estimate_match(a, b)
            except SystemExit as exc:
                refusal = str(exc).split(chr(10))[0]
            except Exception as exc:  # noqa: BLE001 -- named, never silent
                entries.append(bail(
                    f"match estimation failed: {type(exc).__name__}: {exc}"))
                continue
        if match is None:
            # No affine and the re-estimator refused. That refusal is a FACT
            # about the pair and belongs in the manifest -- but the group is
            # still STANDING, so the reviewer gets the panels anyway,
            # with the weaker claim recorded in the manifest.
            entry["video_reason"] = f"the renderer refused this match: {refusal}"
            try:
                out = review_dir / f"group{i + 1:02d}_unverified.png"
                _plain_pair(a_col if a_col is not None else a,
                            b_col if b_col is not None else b,
                            uids[0].split(":", 1)[-1],
                            uids[1].split(":", 1)[-1],
                            f"{group.get('kind')}: the detector matched these "
                            f"panels; the renderer could not verify the fit "
                            f"({(refusal or '')[:90]})", out)
                entry["exhibit_png"] = _rel(out, paper_dir)
                entry["exhibit_reason"] = (
                    "unboxed: no affine was recorded and the geometric fit "
                    "could not be re-verified, so the panels are shown "
                    "without a region drawn")
            except Exception as inner:  # noqa: BLE001
                entry["exhibit_reason"] = (
                    f"the renderer refused this match ({refusal}) and the "
                    f"plain fallback also failed: {type(inner).__name__}: {inner}")
            entries.append(entry)
            continue

        stem = f"group{i + 1:02d}_{group.get('kind')}"
        override = overrides.get(stem) or {}
        label_a = str(override.get("a") or panel_label(group, uids[0]))
        label_b = str(override.get("b") or panel_label(group, uids[1]))
        if override:
            entry["labels_overridden"] = {k: override[k] for k in ("a", "b") if override.get(k)}
        try:
            out = review_dir / f"{stem}.png"
            sentence = _control_sentence(block) if block is not None else ""
            # A measured channel/overlay block says WHY the aligned pixels
            # disagree where they do: a second channel was added. Without
            # this the control's sentence on `10.7554--elife.62155` read
            # "nothing coherent inside them is the same" about a green
            # channel that is manifestly inside the merge beside it.
            _ov_text = _overlay_describe((stats or {}).get("channel_overlay")
                                         or group.get("channel_overlay"))
            if _ov_text:
                sentence = (sentence + " " if sentence else "") + _ov_text
            extras = []
            if stats.get("flip"):
                extras.append("MIRRORED: the right-hand panel is a left-right "
                              "flip of the boxed region; its box is drawn in "
                              "its own frame, and the rotation above is "
                              "measured after the mirror.")
            if sentence:
                extras.append(sentence)
            animator.pubpeer_figure(a, b, match, label_a, label_b,
                                    title, doi, out,
                                    a_color=a_col, b_color=b_col,
                                    extra_lines=extras or None)
            entry["exhibit_png"] = _rel(out, paper_dir)
            entry["exhibit_verified"] = True
            # A previous render of this index may have left the plain
            # fallback beside the boxed exhibit (the real IMGDUP-3 of
            # `10.3390--ijms13078514` did, after the recorded-fit change);
            # a folder browser would see both. One exhibit per index.
            stale_plain = review_dir / f"group{i + 1:02d}_unverified.png"
            if stale_plain.exists():
                try:
                    stale_plain.unlink()
                except OSError:
                    pass
            entry["exhibit_reason"] = (
                f"boxed from {geometry}"
                + (f"; {sentence}" if sentence else
                   "; not compared against an unaligned control"))
        except Exception as exc:  # noqa: BLE001
            entry["exhibit_reason"] = (
                f"exhibit render failed: {type(exc).__name__}: {exc}")

        # A video already on disk is re-attached, never re-rendered and
        # never NULLED: every manifest rewrite (each adjudication pass runs
        # one with render_videos=False) used to drop the reference to a
        # rendered file, so minutes of paid render vanished from the feed
        # while the .mp4 sat orphaned beside it.
        # Since 2026-09-08 the file carries the DOI (`video_paths`); a
        # legacy bare name on disk is honoured, and a re-render (repair)
        # writes the named file and retires the legacy one it replaces.
        target_mp4, legacy_mp4 = video_paths(review_dir, slug, stem)
        existing_mp4 = (target_mp4 if target_mp4.exists()
                        else legacy_mp4 if legacy_mp4.exists() else target_mp4)
        old = previous.get(tuple(uids), {})
        if want_video and existing_mp4.exists():
            entry["video_mp4"] = _rel(existing_mp4, paper_dir)
            entry["video_reason"] = f"{why}; already rendered"
            if old.get("video_render"):
                entry["video_render"] = old["video_render"]
            if old.get("video_encoding"):
                entry["video_encoding"] = old["video_encoding"]
        repair = repair_existing and _video_needs_repair(old, card)
        if want_video and videos_left > 0 and (not existing_mp4.exists() or repair):
            try:
                entry["video_mp4"] = _rel(_render_video(
                    animator, target_mp4, a, b, match,
                    label_a, label_b, card=card,
                    a_color=a_col, b_color=b_col), paper_dir)
                if existing_mp4 != target_mp4 and existing_mp4.exists():
                    existing_mp4.unlink()   # the legacy name, now superseded
                entry["video_render"] = _video_stamp(card)
                encoding_path = target_mp4.with_suffix('.encoding.json')
                if encoding_path.is_file():
                    entry['video_encoding'] = json.loads(encoding_path.read_text())
                entry["video_reason"] = why
                missing = entry["video_render"]["missing_citation_fields"]
                if missing:
                    entry["video_reason"] += "; citation unavailable: " + ", ".join(missing)
                videos_left -= 1
            except Exception as exc:  # noqa: BLE001
                entry["video_reason"] = (
                    f"video render failed: {type(exc).__name__}: {exc}")
        elif want_video and not entry["video_mp4"]:
            entry["video_reason"] = (
                f"{why}, but the per-paper cap of {max_videos} video(s) was "
                f"already spent on stronger groups (this one ranked "
                f"{rank + 1})")
        entries.append(entry)

    stale_removed = _prune_stale_exhibits(review_dir, paper_dir, entries)

    # Every PDF in the paper, relative, so a viewer can resolve the page a
    # placement names without guessing which document it belongs to.
    pdfs = sorted(_rel(q, paper_dir) for q in paper_dir.glob("*.pdf"))
    manifest = {
        "paper_id": result.get("paper_id", paper_dir.name),
        "paper_dir": str(paper_dir),
        "pdfs": pdfs,
        "paths_are": "relative to paper_dir",
        "n_groups": len(groups),
        "n_exhibits": sum(1 for e in entries if e["exhibit_png"]),
        "n_videos": sum(1 for e in entries if e["video_mp4"]),
        "video_policy": (
            "Videos are not rendered automatically (since 2026-09-30). The explicit "
            "image-render-videos command renders standing transformed matches with "
            "rotation >30 degrees or flip plus >=25 percent zoom; rotations within "
            "3 degrees of 180 are always excluded. "
            "A group with no video carries the reason in `video_reason`."),
        "groups": sorted(entries, key=lambda e: e["group_index"]),
        "stale_exhibits_removed": stale_removed,
        "render_seconds": time.monotonic()-render_started,
    }
    try:
        (review_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=1), encoding="utf-8")
    except OSError as exc:
        manifest["error"] = f"manifest could not be written: {exc}"
    return manifest


VIDEO_RENDER_REVISION = 5  # bundled Herschel title artwork and thumbnail export


def _video_records(paper_dir: Path) -> dict:
    try:
        man = json.loads((paper_dir / "panels" / "review" / MANIFEST_NAME).read_text())
    except (OSError, ValueError):
        return {}
    return {tuple(g.get("panels") or []): g for g in man.get("groups", [])}


def _video_stamp(card) -> dict:
    import hashlib
    fields = ("ref_authors", "ref_title", "ref_journal", "ref_volume", "ref_issue",
              "ref_pages", "ref_year", "doi")
    citation = {k: getattr(card, k, "") for k in fields}
    return {"revision": VIDEO_RENDER_REVISION,
            "citation_sha": hashlib.sha256(json.dumps(citation, sort_keys=True).encode()).hexdigest(),
            "missing_citation_fields": [k for k in ("ref_title", "ref_authors", "ref_journal", "ref_year", "doi")
                                        if not citation[k]]}


def _video_needs_repair(entry: dict, card) -> bool:
    # Legacy clips have no record of what citation was actually burned in.
    return entry.get("video_render") != _video_stamp(card)


def video_todo(paper_dir: Path, *, repair_existing: bool = False) -> dict:
    """How many standing groups of this paper WANT an animation, and how many
    still lack the .mp4 on disk. Free to compute; the render pass uses it to
    touch only papers with work."""
    paper_dir = Path(paper_dir)
    try:
        result = json.loads((paper_dir / "image_duplication_findings.json")
                            .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"eligible": 0, "missing": 0}
    review_dir = paper_dir / "panels" / "review"
    eligible = missing = 0
    repair = 0
    previous = _video_records(paper_dir) if repair_existing else {}
    card = title_card_args(paper_dir) if repair_existing else None
    # Filtered position, because that is the number the writer put in the
    # filename (see `_standing_groups`); either the DOI-named file or the
    # legacy bare one counts as present (see `video_paths`).
    slug = video_slug(paper_dir)
    for i, (_orig, g) in enumerate(_standing_groups(result)):
        want, _why = needs_animation(g)
        if not want:
            continue
        eligible += 1
        if not any(p.exists() for p in video_paths(review_dir, slug, f"group{i + 1:02d}_{g.get('kind')}")):
            missing += 1
        elif repair_existing and _video_needs_repair(previous.get(tuple(g.get("panels") or []), {}), card):
            repair += 1
    return {"eligible": eligible, "missing": missing, **({"repair": repair} if repair_existing else {})}


def _video_worker(item: tuple) -> dict:
    """One paper's render, ProcessPool-shaped: takes strings, returns a
    small summary dict, never raises."""
    paper_dir_str, title, doi, max_videos, *options = item
    paper_dir = Path(paper_dir_str)
    try:
        result = json.loads((paper_dir / "image_duplication_findings.json")
                            .read_text(encoding="utf-8"))
        man = render_review_media(paper_dir, result, render_videos=True,
                                  max_videos=max_videos, title=title, doi=doi,
                                  repair_existing=bool(options and options[0]))
        return {"paper": paper_dir.name,
                "n_videos": man.get("n_videos") or 0,
                "error": man.get("error"),
                "video_errors": [g["video_reason"] for g in man.get("groups", [])
                                 if "video render failed:" in g.get("video_reason", "")],
                "citation_warnings": sorted({f for g in man.get("groups", [])
                                             for f in g.get("video_render", {}).get("missing_citation_fields", [])}),
                "reasons": sorted({g.get("video_reason") or ""
                                   for g in man.get("groups") or []
                                   if not g.get("video_mp4")
                                   and (g.get("transform"))})}
    except Exception as exc:  # noqa: BLE001 -- one paper never stops the pass
        return {"paper": paper_dir.name, "error": f"{type(exc).__name__}: {exc}"}


def _rebuild_worker(item: tuple) -> dict:
    """One paper's exhibit re-render from the findings on disk; never raises."""
    paper_dir_str = item[0]
    paper_dir = Path(paper_dir_str)
    try:
        result = json.loads((paper_dir / "image_duplication_findings.json")
                            .read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"paper": paper_dir.name, "skipped": f"no readable findings ({exc})"}
    if not _standing_groups(result):
        return {"paper": paper_dir.name, "skipped": "no standing group"}
    title, doi = "", paper_dir.name
    try:
        meta = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
        title = str(meta.get("title") or "")
        doi = str(meta.get("doi") or doi)
    except (OSError, ValueError):
        pass
    try:
        man = render_review_media(paper_dir, result, render_videos=False,
                                  title=title, doi=doi)
    except Exception as exc:  # noqa: BLE001 -- one paper never stops the pass
        return {"paper": paper_dir.name, "error": f"{type(exc).__name__}: {exc}"}
    gates = {}
    for g in man.get("groups") or []:
        gates[g.get("exhibit_gate") or "not_measured"] = \
            gates.get(g.get("exhibit_gate") or "not_measured", 0) + 1
    return {"paper": paper_dir.name, "n_groups": man.get("n_groups") or 0,
            "gates": gates, "error": man.get("error")}


def rebuild_exhibits(corpus: str | Path, *, papers=None, workers: int = 1,
                     progress=None) -> dict:
    """Re-render every paper's exhibits and manifest from the findings on
    disk -- the backfill for a measurement that lives in the manifest (the
    unaligned control). Free, local, idempotent: videos already on disk are
    re-attached, never re-rendered, and the sweep stamp is not touched, so
    `retain.is_done` still answers "done" afterwards."""
    from concurrent.futures import ProcessPoolExecutor

    corpus = Path(corpus)
    dirs = [d for d in sorted(corpus.iterdir()) if d.is_dir()
            and (d / "image_duplication_findings.json").exists()
            and (papers is None or d.name in papers)]
    rows: list[dict] = []
    items = [(str(d),) for d in dirs]
    if workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_rebuild_worker, items):
                rows.append(row)
                if progress:
                    progress(_rebuild_line(row))
    else:
        for it in items:
            row = _rebuild_worker(it)
            rows.append(row)
            if progress:
                progress(_rebuild_line(row))
    gates: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("gates") or {}).items():
            gates[k] = gates.get(k, 0) + v
    return {"papers": len(dirs),
            "rebuilt": sum(1 for r in rows if "n_groups" in r and not r.get("error")),
            "skipped": sum(1 for r in rows if r.get("skipped")),
            "errors": sum(1 for r in rows if r.get("error")),
            "gates": gates, "rows": rows}


def _rebuild_line(row: dict) -> str:
    if row.get("error"):
        return f"{row['paper']}: ERROR {row['error']}"
    if row.get("skipped"):
        return f"{row['paper']}: skipped ({row['skipped']})"
    return f"{row['paper']}: {row.get('n_groups', 0)} group(s) {row.get('gates')}"


def render_missing_videos(corpus: str | Path, *, papers=None,
                          max_videos: Optional[int] = None, workers: int = 3,
                          include_unadjudicated: bool = False,
                          repair_existing: bool = False,
                          progress=print) -> dict:
    """Render the animation for every policy-eligible standing group that
    lacks one, corpus-wide, free.

    Dan, 2026-09-08 ("for ones with rotations, please make sure videos have
    been created with title card etc"): the adjudication passes re-render
    the manifest with `render_videos=False`, so a swept-and-adjudicated
    corpus ends up with ZERO videos -- 107 eligible groups on the discovery
    corpus and not one .mp4. This pass renders only what is missing (the
    re-attach rule makes it idempotent), with the title card.

    By default it SKIPS papers whose status file carries no adjudication
    stamp: an in-flight adjudication may clear a group minutes from now
    (wasting the render), and its completion rewrites the manifest this
    pass just wrote. `include_unadjudicated=True` lifts that for a corpus
    that is not being judged right now.
    """
    corpus = Path(corpus)
    cap = max_videos if max_videos and max_videos > 0 else 10 ** 6
    todo: list[tuple] = []
    skipped_unadjudicated = 0
    names = set(papers) if papers else None
    for fp in sorted(corpus.glob("*/image_duplication_findings.json")):
        paper_dir = fp.parent
        if names is not None and paper_dir.name not in names:
            continue
        counts = video_todo(paper_dir, repair_existing=repair_existing)
        if not (counts["missing"] or counts.get("repair")):
            continue
        if not include_unadjudicated:
            try:
                st = json.loads((paper_dir / "panels" /
                                 "image_track_status.json").read_text())
            except (OSError, ValueError):
                st = {}
            if not (st or {}).get("adjudication"):
                skipped_unadjudicated += 1
                continue
        try:
            meta = json.loads((paper_dir / "metadata.json").read_text())
        except (OSError, ValueError):
            meta = {}
        todo.append((str(paper_dir), str(meta.get("title") or ""),
                     str(meta.get("doi") or ""), cap, repair_existing))
    progress(f"{len(todo)} paper(s) with missing or outdated videos"
             + (f"; {skipped_unadjudicated} deferred (no adjudication stamp "
                "yet -- re-run after image-adjudicate, or pass "
                "--include-unadjudicated)" if skipped_unadjudicated else ""))
    rows: list[dict] = []
    if todo:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_video_worker, t): t[0] for t in todo}
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                progress(f"  {row['paper']}: "
                         + (row.get("error")
                            or f"{row['n_videos']} video(s)"))
    return {"papers_rendered": len(rows),
            "n_videos": sum(r.get("n_videos") or 0 for r in rows),
            "errors": [r for r in rows if r.get("error") or r.get("video_errors")],
            "citation_warnings": [r for r in rows if r.get("citation_warnings")],
            "skipped_unadjudicated": skipped_unadjudicated,
            "rows": rows}


#: Bundled title-card artwork, optionally overridden by an environment path.
#: The default works in a standalone installation without the website checkout.
_TITLE_LOGO_ENV = "METASCIENCE_TITLE_LOGO"
_TITLE_MARK_ENV = "METASCIENCE_TITLE_BRAND_MARK"
_TITLE_LOGO_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "data"
    / "public" / "assets" / "herschel-observatory-cropped.png",
)


def _title_artwork(env_name: str, candidates=()) -> Optional[str]:
    import os
    p = os.environ.get(env_name)
    if p:
        return p if Path(p).exists() else None
    for cand in candidates:
        if Path(cand).exists():
            return str(cand)
    return None


def title_card_args(paper_dir: Path, doi: str = ""):
    """The argparse-shaped namespace `animate_panel_match.title_slide` reads,
    built from the paper's own metadata.json.

    Dan, 2026-09-08: pipeline videos rendered bare -- `title_slide` was only
    reachable from the standalone CLI's flags, so every video the review
    system served opened cold on two panels with no statement of whose paper
    this is or who produced the video. Returns None when the metadata gives
    neither a title nor a journal (the same gate `main()` applies): a card
    asserting nothing would be five seconds of empty slide.
    """
    from argparse import Namespace
    try:
        meta = json.loads((Path(paper_dir) / "metadata.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    names = []
    from ..paper_metadata import build_authors_list, doi_of
    for a in meta.get("authors_list") or build_authors_list(meta):
        if isinstance(a, dict) and (a.get("family") or a.get("full")):
            fam = a.get("family") or ""
            initials = "".join(w[0] for w in str(a.get("given") or "").split())
            names.append(f"{fam} {initials}".strip() if fam
                         else str(a.get("full")))
    if len(names) > 12:
        names = names[:12] + ["et al."]
    card = Namespace(
        logo=_title_artwork(_TITLE_LOGO_ENV, _TITLE_LOGO_CANDIDATES),
        brand_mark=_title_artwork(_TITLE_MARK_ENV),
        ref_authors=", ".join(names),
        ref_title=str(meta.get("title") or ""),
        ref_journal=str(meta.get("journal_normalized")
                        or meta.get("journal") or ""),
        ref_volume=str(meta.get("volume") or ""),
        ref_issue=str(meta.get("issue") or ""),
        ref_pages=str(meta.get("pages") or ""),
        ref_year=str(meta.get("year") or ""),
        doi=str(doi or meta.get("doi") or doi_of(Path(paper_dir)) or ""),
    )
    if not (card.logo or card.ref_title or card.ref_journal):
        return None
    return card


def _render_video(animator, out_path: Path, a, b, match,
                  label_a: str, label_b: str, fps: int = 30,
                  card=None, a_color=None, b_color=None, thumbnail_path=None, context_frame=None) -> Path:
    """The acts `animate_panel_match.main` renders, without its CLI --
    title card included when `card` carries a reference, and the same
    `UI = height/720` scaling `main()` sets, so a pipeline video and a
    hand-rendered one are the same production. `a_color`/`b_color` are
    the colour originals the exhibit already used; without them the
    video was greyscale (Dan, 2026-09-08) while the paper is not."""
    label_a, label_b = video_figure_label(label_a), video_figure_label(label_b)
    width, height = 1600, 900
    animator.UI = height / 720.0
    vid = animator.Video(out_path, (width, height), fps)
    if card is not None:
        title_frame = animator.title_slide(vid, card)
        if thumbnail_path is not None:
            import cv2
            if not cv2.imwrite(str(thumbnail_path), title_frame):
                raise OSError("Could not save title-card thumbnail")
    if context_frame is not None:
        vid.emit(context_frame, 2.5, key="source_context")
    pair = animator.PairRenderer(vid, a, b, match, label_a, label_b,
                                 a_color=a_color, b_color=b_color)
    pair.act_side_by_side("", "")
    pair.act_warp()
    pair.act_blink()
    return vid.close()


# ---------------------------------------------------------------------------
# The one-image summary for a review item
# ---------------------------------------------------------------------------

#: The workbench comparator's box colours, matched here so the PNG a reviewer
#: downloads and the screen they judged on cannot disagree about which side
#: is which (Comparator.tsx: A = #e11, B = #1c1).
SUMMARY_BOX_A = (238, 17, 17)
SUMMARY_BOX_B = (17, 204, 17)

_SUMMARY_MAX_PANEL_H = 720


def summary_figure(item: dict, out_path: str | Path,
                   corpus_root: str | Path | None = None) -> dict:
    """One text-free comparison PNG: original panels and recorded boxes.

    Labels, caption and verification caveats remain in the item and returned
    metadata. Missing boxes produce plain panels and ``boxed=False``.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return {"error": "Pillow is not installed, so no summary image "
                         "can be drawn", "refusal": "pil_unavailable"}

    out_path = Path(out_path)
    panels = [p for p in (item.get("panels") or []) if isinstance(p, dict)]
    ms = item.get("measurements") or {}
    regions = ms.get("regions") if isinstance(ms.get("regions"), list) else None
    is_clone = (item.get("detector_kind") == "intra_panel_clone"
                and regions and len(panels) >= 1)
    if is_clone:
        panels = panels[:1]
    else:
        panels = panels[:2]
    if not panels:
        return {"error": "this item names no panels", "refusal": "panel_missing"}

    heads = {p.get("dir"): p for p in (item.get("papers") or [])
             if isinstance(p, dict)}

    def _abs_panel(p: dict) -> Optional[Path]:
        if not p.get("image"):
            return None
        head = heads.get(p.get("paper_dir")) or {}
        base = p.get("paper_path") or head.get("path")
        if not base and corpus_root and p.get("paper_dir"):
            base = Path(corpus_root) / p["paper_dir"]
        if not base:
            return None
        cand = Path(base) / p["image"]
        return cand if cand.exists() else None

    images = []
    for i, p in enumerate(panels):
        path = _abs_panel(p)
        if path is None:
            return {"error": f"no panel image on disk for "
                             f"{'AB'[i] if i < 2 else i} ({p.get('uid')}): "
                             f"{p.get('image_unavailable_reason') or 'not found'}",
                    "refusal": "panel_missing"}
        try:
            images.append(Image.open(path).convert("RGB"))
        except OSError as exc:
            return {"error": f"panel image unreadable ({path.name}: {exc})",
                    "refusal": "panel_missing"}

    def _tag(i: int) -> str:
        return "AB"[i] if i < 2 else str(i)

    boxes: list = []
    if is_clone:
        src = next((r.get("bbox") for r in regions if r.get("role") in {"source", "A"}), None)
        cpy = next((r.get("bbox") for r in regions if r.get("role") in {"copy", "B"}), None)
        boxes = [[(src, SUMMARY_BOX_A), (cpy, SUMMARY_BOX_B)]]
    else:
        boxes = [[(ms.get("inlier_box_a"), SUMMARY_BOX_A)],
                 [(ms.get("inlier_box_b"), SUMMARY_BOX_B)]][:len(images)]
        # Further regions the same pair shares under another placement
        # (`image_analysis._additional_regions`): boxed in the same colours.
        for extra in ms.get("additional_regions") or []:
            for per, key, colour in zip(boxes, ("inlier_box_a", "inlier_box_b"),
                                        (SUMMARY_BOX_A, SUMMARY_BOX_B)):
                per.append((extra.get(key), colour))
    if not is_clone and ms.get("flip") and len(images) > 1:
        w = images[1].width
        boxes[1] = [([w - box[2], box[1], w - box[0], box[3]], colour)
                    if isinstance(box, (list, tuple)) and len(box) == 4 else (box, colour)
                    for box, colour in boxes[1]]
    boxed = any(b for per in boxes for b, _c in per if b)

    # Common display height; downscale only (LANCZOS), never upscale -- a
    # blown-up panel would show detail the paper does not contain.
    target_h = min(_SUMMARY_MAX_PANEL_H, max(im.height for im in images))
    scales = [min(1.0, target_h / im.height) for im in images]
    disp = [im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))),
                      Image.LANCZOS) if s < 1.0 else im
            for im, s in zip(images, scales)]

    margin, gap = 12, 18
    panels_w = sum(im.width for im in disp) + gap * (len(disp) - 1)
    W = panels_w + 2 * margin
    # Compatibility metadata, available to report callers outside the image.
    footer_texts = []
    for i, p in enumerate(panels):
        head = heads.get(p.get("paper_dir")) or {}
        doi = head.get("doi")
        ref = f" — doi.org/{doi}" if doi else ""
        what = p.get("figure_label") or str(p.get("uid") or "").split(":", 1)[-1]
        footer_texts.append(f"{_tag(i)}: {p.get('paper_dir')} {what}{ref}")
    if is_clone and panels:
        footer_texts = [footer_texts[0] +
                        "  (red = A, green = B, within one panel; copying direction unknown)"]
    if not boxed:
        footer_texts.append("No region is boxed: the geometric fit was not "
                            "verified, so the panels are shown plain.")
    elif not is_clone:
        footer_texts.append(box_footer(ms.get("control")))
    H = max(im.height for im in disp) + 2 * margin
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    x, y = margin, margin
    stroke = max(3, target_h // 220)
    for im, s, per_boxes in zip(disp, scales, boxes):
        canvas.paste(im, (x, y))
        draw.rectangle([x - 1, y - 1, x + im.width, y + im.height],
                       outline=(190, 190, 190), width=1)
        for b, colour in per_boxes:
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            x0, y0, x1, y1 = (float(v) * s for v in b)
            draw.rectangle([x + x0, y + y0, x + min(x1, im.width - 1),
                            y + min(y1, im.height - 1)],
                           outline=colour, width=stroke)
        x += im.width + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    # Historical key retained for callers; this text is no longer rasterized.
    return {"png": str(out_path), "width": W, "height": H, "boxed": boxed,
            "footer": " ".join(footer_texts)}
