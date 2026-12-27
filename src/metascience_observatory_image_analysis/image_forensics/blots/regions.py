"""Which images the blot pass reads, and where in them the blots are.

PARENTS are whole images with a file on disk in the swept paper's
`panels/`: embedded streams, the visible crop standing in for a partly shown
stream, a tile composite standing in for its strips. Splitter crops are not
parents -- they are REGIONS of one, which is the point of reading parents:
MEASURED on the Berrio dev half (2026-09-28) the allegation is almost always
a protein ROW, and a row is never a splitter panel.

Two parents the detector WITHHOLDS from its tiers are scanned here on
purpose: `tiny` (a 390x21 band row is exactly that) and `tile_member` (a
blot stack sliced into strips). Everything else the run withheld --
furniture, never-displayed or unresolved placements, stencils -- is not
scanned, and is COUNTED by its reason, never dropped silently.

A blot REGION has a basis:

    both        a band-row strip at least half inside a learned `Blots` box
    band_rows   a strip outside every learned box (the finder alone)
    learned     a learned box with no strip inside it: kept, with the named
                refusal `no_band_rows_found` -- a recall gap of the finder,
                never "no blot"

Containment, not IoU: a learned box covers a whole blot stack and a strip is
one row of it, so their IoU is near zero exactly when they agree.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .common import Refusal

#: Withheld from the detector's tiers, scanned here (module docstring).
SCANNED_SKIP_REASONS = frozenset({"tiny", "tile_member"})
#: A strip whose area lies at least this much inside a learned Blots box
#: is that box's (basis `both`).
CONTAINED_FRAC = 0.5
#: The learned class this pass reads; class names come from the model file.
BLOTS_CLASS = "Blots"
_RENDITION_ROLES = frozenset({"pmc_render", "publisher_render"})


@dataclass
class Parent:
    """One image the pass reads, with the run's record of it."""
    record: dict
    png: Path

    @property
    def uid(self) -> str:
        return self.record["uid"]

    @property
    def panel_id(self) -> str:
        return self.record["panel_id"]

    @property
    def skip_reason(self) -> Optional[str]:
        return self.record.get("skip_reason")

    @property
    def figure_labels(self) -> list[str]:
        return list(self.record.get("figure_labels") or [])


def _key(record: dict, panel_id: Optional[str]) -> tuple:
    """A panel id names an image only WITHIN one document: a paper's PDF and
    its supplement can both hold an `xref37`."""
    return record.get("doc"), panel_id


def image_file(record: dict, panels_dir: Path, *, shared_id: bool = False) -> Optional[Path]:
    """Where the record's own pixels should be, or None when that is unknown.

    A supplement's images are in `panels/si_<name>/`, so the recorded location
    decides. `image_path` is absolute and may name a workspace that has since
    been removed; only its part below `panels/` is used. An index with neither
    falls back to `<panel_id>.png`, but never for an id that two documents
    share: that file could be the other document's image."""
    for where in (record.get("image_relpath"), record.get("image_path")):
        parts = Path(where).parts if where else ()
        if "panels" in parts:
            # The LAST `panels`: a corpus folder above it may have that name too.
            last = len(parts) - 1 - parts[::-1].index("panels")
            return Path(panels_dir).joinpath(*parts[last + 1:])
    return None if shared_id else Path(panels_dir) / f"{record['panel_id']}.png"


def select_parents(index: dict, panels_dir: Path) -> tuple[list[Parent], Counter]:
    """(parents to scan, {reason: count} of image records NOT scanned).

    A splitter crop with no file of its own is a region, not an image, and
    is neither scanned nor counted."""
    records = list(index.get("panels") or [])
    by_id = {_key(r, r.get("panel_id")): r for r in records}
    docs_per_id = Counter(pid for _, pid in by_id)
    in_composite = {_key(r, m) for r in records
                    if r.get("acquisition") == "tile_composite" and not r.get("skip_reason")
                    for m in (r.get("member_panel_ids") or [])}
    parents: list[Parent] = []
    not_scanned: Counter = Counter()
    for r in records:
        pid = r.get("panel_id")
        if not pid:
            not_scanned["record_without_panel_id"] += 1
            continue
        png = image_file(r, panels_dir, shared_id=docs_per_id[pid] > 1)
        if r.get("acquisition") == "crop_segment":
            parent = by_id.get(_key(r, r.get("parent_panel_id"))) or {}
            if parent.get("skip_reason") != "visible_crops_only":
                continue                      # a splitter crop: a region, not a parent
        reason = r.get("skip_reason")
        if reason is not None and reason not in SCANNED_SKIP_REASONS:
            not_scanned[str(reason)] += 1
        elif _key(r, pid) in in_composite:
            not_scanned["tile_member_in_composite"] += 1
        elif png is None or not png.exists():
            not_scanned["no_image_file"] += 1
        else:
            parents.append(Parent(r, png))
    return parents, not_scanned


# ---------------------------------------------------------------------------
# The learned arm
# ---------------------------------------------------------------------------

@dataclass
class LearnedArm:
    """The panel model's `Blots` boxes on one parent, or why there are none.

    `state` is `ran` (boxes may be empty: the model looked and saw no blot),
    `refused` (the model was asked and could not answer) or `not_run` (no
    model on this machine and no typed crops from the run)."""
    state: str
    boxes: list[dict] = field(default_factory=list)
    source: str = ""
    refusal: Optional[Refusal] = None
    n_below_side_floor: int = 0


def learned_blots(parent: Parent, shape: tuple[int, int],
                  detect: Optional[Callable[[Path], dict]],
                  index: dict) -> LearnedArm:
    """Blots boxes [r0, c0, r1, c1] in the parent's pixels.

    With a model (`detect`, e.g. `panel_detector.detect_panels_png` bound to
    the weights) every post-NMS `Blots` detection is kept, INCLUDING those
    under the side floor the splitter applies -- 93.9% of panels600's
    annotated blots are under 100 px (docs/panel_detector_weights.md), and
    the splitter discards their coordinates. Without one, the run's own
    typed crops are used (`run_crops`: floor-sized boxes only, said so)."""
    if detect is not None:
        seg = detect(parent.png)
        if seg.get("unavailable"):
            return LearnedArm("refused", source="detector",
                              refusal=Refusal("detector_unavailable", str(seg.get("reason"))))
        from ..panel_detector import min_panel_side
        floor = min_panel_side(*shape)
        boxes = []
        for d in seg.get("detections") or []:
            if d.get("class") != BLOTS_CLASS:
                continue
            r0, c0, r1, c1 = (int(v) for v in d["box"])
            boxes.append({"box": [r0, c0, r1, c1], "confidence": d.get("confidence"),
                          "below_side_floor": min(r1 - r0, c1 - c0) < floor})
        return LearnedArm("ran", boxes, "detector",
                          n_below_side_floor=sum(b["below_side_floor"] for b in boxes))
    crops = [r for r in index.get("panels") or []
             if _key(r, r.get("parent_panel_id")) == _key(parent.record, parent.panel_id) and r.get("crop_box")
             and r.get("segmenter") == "learned"]
    if crops:
        return LearnedArm("ran", [{"box": [int(v) for v in r["crop_box"]],
                                   "confidence": r.get("panel_type_confidence"),
                                   "below_side_floor": False}
                                  for r in crops if r.get("panel_type") == BLOTS_CLASS],
                          "run_crops")
    return LearnedArm("not_run", source="",
                      refusal=Refusal("typer_not_run", "no panel model on this machine and no "
                                      "learned crops in the run -- NOT 'no blots'"))


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

@dataclass
class Region:
    parent_uid: str
    box: tuple[int, int, int, int]
    basis: str
    strip: Any = None                        # strips.Strip for `both` / `band_rows`
    learned_box: Optional[int] = None        # index into LearnedArm.boxes
    refusal: Optional[Refusal] = None


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b) -> int:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def contained(inner, outer) -> float:
    """Share of `inner`'s area inside `outer`."""
    a = _area(inner)
    return _inter(inner, outer) / a if a else 0.0


def merge_regions(parent_uid: str, strips: list, learned: LearnedArm) -> list[Region]:
    """Band-row strips and learned boxes of one parent as basis-tagged regions."""
    boxes = [tuple(b["box"]) for b in learned.boxes]
    out: list[Region] = []
    claimed: set[int] = set()
    for s in strips:
        inside = [k for k, lb in enumerate(boxes) if contained(s.box, lb) >= CONTAINED_FRAC]
        if inside:
            k = max(inside, key=lambda k: contained(s.box, boxes[k]))
            claimed.add(k)
            out.append(Region(parent_uid, tuple(s.box), "both", strip=s, learned_box=k))
        else:
            out.append(Region(parent_uid, tuple(s.box), "band_rows", strip=s))
    for k, lb in enumerate(boxes):
        if k not in claimed:
            out.append(Region(parent_uid, lb, "learned", learned_box=k,
                              refusal=Refusal("no_band_rows_found",
                                              "the panel model calls this a blot and the band-row "
                                              "finder found no row in it -- a finder recall gap")))
    return out


def pair_exclusion(pa: Parent, a: Region, pb: Parent, b: Region) -> Optional[str]:
    """Why two strip regions must NOT be compared, or None.

    `same_pixels`: overlapping boxes in one image, or two copies of one
    stream (equal content hash) -- a match would be a tautology.
    `alternate_rendition`: a figure's PMC and publisher renders, the same
    rule as `image_analysis._alternate_rendition_pair` (repeated here, not
    imported: the detector module is not a dependency of this pass)."""
    if pa.uid == pb.uid:
        return "same_pixels" if _inter(a.box, b.box) > 0 else None
    sha_a, sha_b = pa.record.get("content_sha256"), pb.record.get("content_sha256")
    if sha_a and sha_a == sha_b:
        return "same_pixels"
    if {pa.record.get("doc_role"), pb.record.get("doc_role")} == _RENDITION_ROLES:
        from ..figure_context import figure_key
        keys = []
        for p in (pa, pb):
            named = [pl for pl in (p.record.get("placements") or []) if pl.get("figure_label")]
            if len(named) != 1 or named[0].get("label_ordinal"):
                return None
            keys.append(figure_key(named[0]["figure_label"]))
        if keys[0] and keys[0] == keys[1]:
            return "alternate_rendition"
    return None
