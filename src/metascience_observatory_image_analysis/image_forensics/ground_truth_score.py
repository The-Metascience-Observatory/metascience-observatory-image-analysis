"""Score one paper's retained detector output against a hand-made ground truth.

The ground truth (`eval/ground_truth/image/<paper>.json`) names panels by
figure and printed grid position (row label / column label); this maps each
to the detector's panel records -- the figure's parent stream (by document +
xref, from the ground truth's `sources`), its renderer-verified visible crop,
and every crop whose centre falls in that grid cell -- and calls an issue
CAUGHT when one retained evidence group holds a panel SPECIFIC to each side
of the pair. A group that only demoted the pair to context is reported as
`caught-as-context:<kind>` and does not count.

The reasons are the diagnosis: `no panel for side` means the figure was never
split into that cell; `panels present, no group` means the pair was compared
(or withheld) and nothing fired; a context kind means it fired and a rule
demoted it.

Moved here from `scripts/image_ground_truth_score.py` (2026-10-01) so the
regression gate can score it, and fixed on the way:

  * A whole-figure root (the stream, or its `-visible1` crop) was added to
    BOTH sides of a within-figure pair. A group holding only {root, crop of
    side B} then satisfied `(G & A) != (G & B)` and was CAUGHT, though
    nothing in it is specific to side A. A root shared by both sides now
    stands for neither; a root specific to one side (a cross-figure pair
    whose figure was never split) still does, and the catch says so in
    `basis`. No real catch on nn.3070 or jcs.113191 rested on a shared
    root when measured -- the defect was latent.
  * The first matching group won even when it was a context demotion and a
    later group held the same pair as evidence; evidence now wins.
  * LESSONS.md section 13: this scorer has already reported one found issue
    as missed (row clustering absorbed a tall chart as a row). Before
    changing a detector to satisfy it, confirm its mapping against the run's
    raw groups for at least one case.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_panels(paper_dir: Path) -> list[dict]:
    idx = json.loads((Path(paper_dir) / "panels" / "panel_index.json").read_text(encoding="utf-8"))
    panels = idx["panels"]
    # Retained PNGs live under panels/<name>.png; the index's image_path may
    # point at a reclaimed work dir.
    for p in panels:
        doc, name = p["uid"].split(":", 1)
        # A supplement's streams are retained under panels/si_<pdf stem>/,
        # and its xref numbers collide with the article's: xref23 of the
        # main PDF and xref23 of the supplement are different images.
        sub = Path(paper_dir) / "panels" / f"si_{doc[:-4] if doc.endswith('.pdf') else doc}"
        cands = [sub / f"{name}.png"] if sub.is_dir() else [Path(paper_dir) / "panels" / f"{name}.png"]
        p["_png"] = next((str(c) for c in cands if c.exists()), None)
        if p["_png"] is None and p.get("image_path") and Path(p["image_path"]).exists():
            p["_png"] = p["image_path"]
    return panels


def _doc_matches(uid: str, doc_hint: str) -> bool:
    doc = uid.split(":", 1)[0]
    if doc_hint == "main":
        return "supplement" not in doc.lower() and not doc.startswith("si_")
    return doc_hint.lower() in doc.lower()


def _name(uid: str) -> str:
    return uid.split(":", 1)[-1]


def figure_panels(panels: list[dict], src: dict) -> tuple[list[dict], dict | None]:
    """The parent stream(s) for a figure and their crops."""
    xref = f"xref{src['xref']}"
    parents = [p for p in panels
               if _doc_matches(p["uid"], src["doc"])
               and _name(p["uid"]) in (xref, f"{xref}-visible1")
               and not p.get("parent_panel_id")]
    # The visible crop is itself a child of the stream; treat both as roots.
    roots = {_name(p["uid"]) for p in parents}
    visible = [p for p in panels if _doc_matches(p["uid"], src["doc"])
               and _name(p["uid"]) == f"{xref}-visible1"]
    for v in visible:
        if _name(v["uid"]) not in roots:
            parents.append(v)
            roots.add(_name(v["uid"]))
    crops = [p for p in panels if p.get("parent_panel_id") in roots
             and _doc_matches(p["uid"], src["doc"])]
    return parents + crops, (parents[0] if parents else None)


def _cluster_1d(values: list[float], tol: float) -> list[float]:
    """Cluster centres along one axis: sorted values start a new cluster at a
    gap wider than `tol`. Returns each cluster's mean, in order."""
    vs = sorted(values)
    if not vs:
        return []
    clusters: list[list[float]] = [[vs[0]]]
    for v in vs[1:]:
        if v - clusters[-1][-1] > tol:
            clusters.append([v])
        else:
            clusters[-1].append(v)
    return [sum(c) / len(c) for c in clusters]


#: Panel types that are not part of a micrograph grid. A figure's bar charts
#: are taller than its micrographs and sit at y-centres BETWEEN the
#: micrograph rows, so clustering over them absorbs a chart as a row and
#: shifts every row below it -- which is what reported `10.1242/jcs.113191`
#: Figure S6 as a miss when the detector had in fact found it (2026-09-14).
#: The labelled grid is the image block; charts are excluded from the
#: clustering, and only when that leaves too few crops does it fall back to
#: using everything.
CHART_TYPES = frozenset({"Graphs"})


def grid_cells(crops: list[dict], layout: tuple[int, int]) -> dict[str, tuple[int, int]]:
    """Each crop's (row, col) in the printed grid, from the crops' own
    centres: rows and columns are natural clusters (a gap wider than half a
    crop), and the labelled grid is the FIRST `rows` row-clusters from the
    top and the FIRST `cols` column-clusters from the left. A figure that
    carries a second panel below or a chart beside the micrographs (Supp.
    Fig. 4 of nn.3070: panel b and a bar chart under panel a's 6 x 3 grid)
    still maps, and a crop outside the labelled block gets no cell."""
    rows, cols = layout
    boxes = [c for c in crops if c.get("crop_box")]
    images = [c for c in boxes if c.get("panel_type") not in CHART_TYPES]
    if len(images) >= rows * cols:
        boxes = images
    if not boxes:
        return {}
    hs = sorted(c["crop_box"][2] - c["crop_box"][0] for c in boxes)
    ws = sorted(c["crop_box"][3] - c["crop_box"][1] for c in boxes)
    tol_y, tol_x = 0.5 * hs[len(hs) // 2], 0.5 * ws[len(ws) // 2]
    ys = _cluster_1d([(c["crop_box"][0] + c["crop_box"][2]) / 2.0 for c in boxes], tol_y)[:rows]
    xs = _cluster_1d([(c["crop_box"][1] + c["crop_box"][3]) / 2.0 for c in boxes], tol_x)[:cols]
    out = {}
    for c in boxes:
        cy, cx = (c["crop_box"][0] + c["crop_box"][2]) / 2.0, (c["crop_box"][1] + c["crop_box"][3]) / 2.0
        r = min(range(len(ys)), key=lambda i: abs(ys[i] - cy)) if ys else None
        k = min(range(len(xs)), key=lambda i: abs(xs[i] - cx)) if xs else None
        if r is None or k is None or abs(ys[r] - cy) > tol_y or abs(xs[k] - cx) > tol_x:
            continue
        out[c["uid"]] = (r, k)
    return out


def side_panels(panels: list[dict], gt: dict, side: dict) -> dict[str, Any]:
    """{cell: uids of crops in the side's grid cell, roots: uids of the
    figure's whole-figure records, note}. Roots are kept apart from cell
    crops: a root contains every cell of its figure, so it can stand for a
    side only when the other side is in a different figure."""
    if "bbox_pt" in side or ("panel_uid" in side and "row" not in side):
        # Recorded in the workbench: located by page box, never by grid.
        uids, note = located_uids(panels, side)
        return {"cell": uids, "roots": set(), "note": note}
    fig = gt["figures"][side["figure"]]
    src = fig["source"]
    rows, cols = fig["rows"], fig["columns"]
    layout = (len(rows), len(cols))
    r, c = rows.index(side["row"]), cols.index(side["col"])
    members, root = figure_panels(panels, src)
    if root is None:
        return {"cell": set(), "roots": set(), "note": "figure stream not in the panel index"}
    root_names = {_name(p["uid"]) for p in members
                  if not p.get("parent_panel_id") or _name(p["uid"]).endswith("-visible1")}
    crops = [p for p in members if _name(p["uid"]) not in root_names]
    # Crops of the SAME parent lay out the grid; several parents (the
    # stream and its visible crop, or two deliveries) each get their own.
    cells: dict[str, tuple[int, int]] = {}
    for parent in {p.get("parent_panel_id") for p in crops}:
        cells.update(grid_cells([p for p in crops if p.get("parent_panel_id") == parent], layout))
    cell = {p["uid"] for p in crops if cells.get(p["uid"]) == (r, c)}
    roots = {p["uid"] for p in members if _name(p["uid"]) in root_names}
    note = f"{len(crops)} crops on the figure" + ("" if crops else " (figure never split)")
    return {"cell": cell, "roots": roots, "note": note}


def _png_size(path: str | None):
    if not path:
        return None
    import cv2
    # imread answers None for a missing or unreadable file: that parent
    # locates nothing, and the side's note says how many panels were found.
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return None if im is None else (im.shape[1], im.shape[0])


def _overlap(a, b) -> float:
    """Intersection over the SMALLER box: a reviewer's box around one panel
    of a grid covers that panel even when drawn loosely."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def _page_boxes(panel: dict, by_uid: dict[str, dict]) -> list[tuple[int, list[float]]]:
    """(page, bbox in PDF points) for a panel: its own placements, or for a
    crop its parent's placement scaled by the crop box (unrotated only)."""
    out = [(pl["page"], pl.get("visible_bbox") or pl["bbox"]) for pl in panel.get("placements") or []
           if pl.get("page") and pl.get("bbox")]
    if out or not panel.get("crop_box") or not panel.get("parent_panel_id"):
        return out
    doc = panel["uid"].split(":", 1)[0]
    parent = by_uid.get(f"{doc}:{panel['parent_panel_id']}")
    size = _png_size(parent.get("_png")) if parent else None
    if not parent or not size:
        return out
    y0, x0, y1, x1 = panel["crop_box"]
    w, h = size
    for pl in parent.get("placements") or []:
        if pl.get("mirrored") or abs(float(pl.get("rotation_deg") or 0)) > 0.5 or not pl.get("bbox"):
            continue
        bx0, by0, bx1, by1 = pl["bbox"]
        sx, sy = (bx1 - bx0) / w, (by1 - by0) / h
        out.append((pl["page"], [bx0 + x0 * sx, by0 + y0 * sy, bx0 + x1 * sx, by0 + y1 * sy]))
    return out


def located_uids(panels: list[dict], side: dict) -> tuple[set[str], str]:
    """A side recorded in the review workbench (`image-reviews-export
    --missed-out`): a box on a page -- and the panel under it, when known --
    instead of a printed grid position."""
    if side.get("panel_uid"):
        known = {p["uid"] for p in panels}
        if side["panel_uid"] in known:
            return {side["panel_uid"]}, "panel recorded with the box"
    by_uid = {p["uid"]: p for p in panels}
    document = str(side.get("document") or "")
    name = document.replace("\\", "/").rsplit("/", 1)[-1]

    def same_doc(uid: str) -> bool:
        doc = uid.split(":", 1)[0]
        # An archived `__runs/<run>/<artifact>` reference carries no file
        # name; it is the paper's main document.
        return doc == name if not document.startswith("__runs/") else _doc_matches(uid, "main")
    uids = {p["uid"] for p in panels if same_doc(p["uid"])
            and any(page == side["page"] and _overlap(box, side["bbox_pt"]) >= 0.5
                    for page, box in _page_boxes(p, by_uid))}
    return uids, f"{len(uids)} panel(s) under the box on p. {side['page']}"


def side_uids(panels: list[dict], gt: dict, side: dict) -> tuple[set[str], str]:
    if "bbox_pt" in side or ("panel_uid" in side and "row" not in side):
        return located_uids(panels, side)
    """Every uid that may stand for a side (cell crops and roots): the old
    script's interface, kept for callers that only need the union."""
    s = side_panels(panels, gt, side)
    return s["cell"] | s["roots"], s["note"]


def group_catches(members: set[str], a: dict, b: dict) -> str | None:
    """'cells' or 'whole_figure' when the group holds DISTINCT panels, one
    specific to each side; None otherwise.

    A root shared by both sides (a within-figure pair) is specific to
    neither and is dropped from both; a side-specific root may stand for its
    side, and the catch is then labelled `whole_figure`."""
    shared = a["roots"] & b["roots"]
    ua = (a["cell"] | a["roots"]) - shared
    ub = (b["cell"] | b["roots"]) - shared
    for x in members & ua:
        for y in members & ub:
            if x != y:
                via_root = x in a["roots"] or y in b["roots"]
                return "whole_figure" if via_root else "cells"
    return None


def score_paper(gt: dict, paper_dir: Path, *, groups: list[dict] | None = None) -> dict[str, Any]:
    """Per-issue outcome for one paper. `groups` defaults to the paper's
    retained `image_duplication_findings.json`; an absent file is
    `findings_present: False`, never an empty group list read as a miss."""
    paper_dir = Path(paper_dir)
    panels = load_panels(paper_dir)
    findings = paper_dir / "image_duplication_findings.json"
    present = groups is not None or findings.exists()
    if groups is None:
        groups = (json.loads(findings.read_text(encoding="utf-8")).get("duplicate_groups", [])
                  if findings.exists() else [])
    rows = []
    for issue in gt["issues"]:
        a_side, b_side = issue["panels"]
        a, b = side_panels(panels, gt, a_side), side_panels(panels, gt, b_side)
        ua, ub = a["cell"] | a["roots"], b["cell"] | b["roots"]
        # Both sides in ONE panel: one unsplit figure, or one grid cell.
        same_panel = (ua == ub and len(ua) == 1) or (a["cell"] == b["cell"] and len(a["cell"]) == 1)
        evidence = context = None
        for i, g in enumerate(groups):
            members = set(g.get("panels", []))
            if same_panel:
                if g.get("kind") == "intra_panel_clone" and members & (a["cell"] or ua):
                    basis = "intra_panel"
                else:
                    continue
            else:
                basis = group_catches(members, a, b)
                if basis is None:
                    continue
            if g.get("duplication_evidence") is not False:
                evidence = (i + 1, g, basis)
                break
            context = context or (i + 1, g, basis)
        hit = evidence or context
        if hit:
            i, g, basis = hit
            status = ("CAUGHT" if hit is evidence
                      else f"caught-as-context:{g.get('kind')}")
            reason = f"IMGDUP-{i} {g.get('kind')}"
        else:
            status, basis = "MISSED", None
            if not ua or not ub:
                reason = ("no panel for " + ("both sides" if not ua and not ub else "one side")
                          + f" ({a['note']}; {b['note']})")
            elif same_panel:
                reason = "both regions sit in one unsplit panel; needs a split or the clone tier"
            else:
                reason = f"panels present ({len(ua)} vs {len(ub)}), no group ({a['note']})"
        rows.append({"id": issue["id"], "status": status, "reason": reason, "basis": basis,
                     "side_a": sorted(_name(u) for u in ua),
                     "side_b": sorted(_name(u) for u in ub)})
    caught = [r["id"] for r in rows if r["status"] == "CAUGHT"]
    return {"paper": gt["paper"], "findings_present": present,
            "issues": len(gt["issues"]), "caught": len(caught),
            "caught_ids": sorted(caught),
            "context_ids": sorted(r["id"] for r in rows if r["status"].startswith("caught-as-context")),
            "rows": rows}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ground_truth", type=Path)
    ap.add_argument("paper_dir", type=Path)
    ap.add_argument("--json", type=Path, default=None, help="Write the per-issue outcome here")
    args = ap.parse_args(argv)
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    result = score_paper(gt, args.paper_dir)
    if not result["findings_present"]:
        print(f"no image_duplication_findings.json under {args.paper_dir}: the paper "
              "was not run (or was refused); nothing scored")
        return 2
    for r in result["rows"]:
        print(f"{r['id']:14} {r['status']:32} {r['reason']}")
    n, caught = result["issues"], result["caught"]
    print(f"\ncaught {caught} of {n} = {100 * caught / max(n, 1):.0f}%  (evidence groups only; "
          "context demotions listed above do not count)")
    if args.json:
        args.json.write_text(json.dumps({"paper": gt["paper"], "caught": caught, "issues": n,
                                         "rows": result["rows"]}, indent=1))
    return 0 if caught * 2 > n else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
