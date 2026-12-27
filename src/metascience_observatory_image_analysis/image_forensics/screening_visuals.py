"""Localized comparison crops for AI; geometric boxes are not a verdict."""

import hashlib
import json
from pathlib import Path


def _clone_regions(packet: dict, destination: Path) -> dict:
    """Materialize the two regions of a one-panel copy/move candidate."""
    from PIL import Image, ImageDraw

    panels = packet.get("panels") or []
    stats = packet.get("measurements") or {}
    regions = stats.get("regions") or []
    if len(panels) != 1 or len(regions) != 2:
        return {"note": "Clone comparison requires one panel and two measured regions",
                "images": [], "type": "within_panel_regions"}
    panel = panels[0]
    path = Path(panel["path"])
    if not path.is_file():
        return {"note": "Clone panel image is unavailable", "images": [],
                "type": "within_panel_regions"}
    image = Image.open(path).convert("RGB")
    boxes = []
    for region in regions:
        raw = region.get("bbox") or []
        if len(raw) != 4:
            return {"note": "Clone region has no valid bounding box", "images": [],
                    "type": "within_panel_regions"}
        x0, y0, x1, y1 = [int(v) for v in raw]
        box = (max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1))
        if box[2] <= box[0] or box[3] <= box[1]:
            return {"note": "Clone region falls outside the panel", "images": [],
                    "type": "within_panel_regions"}
        boxes.append(box)
    key = hashlib.sha256(json.dumps({"sha": panel.get("sha256"), "boxes": boxes},
                                    sort_keys=True).encode()).hexdigest()
    out = destination / key
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for candidate, region, box in zip(("A", "B"), regions, boxes):
        target = out / f"clone_region_{candidate.lower()}.png"
        if not target.exists():
            image.crop(box).save(target)
        records.append({"path": str(target), "role": f"clone_region_{candidate.lower()}",
                        "candidate": candidate, "bbox": list(box),
                        "region_role": region.get("role"), "uid": panel.get("uid"),
                        "document_id": (panel.get("document") or {}).get("id")})
    overview_path = out / "clone_overview.png"
    if not overview_path.exists():
        overview = image.copy()
        draw = ImageDraw.Draw(overview)
        for candidate, box, colour in zip(("A", "B"), boxes, ("red", "lime")):
            draw.rectangle(box, outline=colour, width=max(2, min(image.size) // 250))
            draw.text((box[0] + 3, box[1] + 3), candidate, fill=colour,
                      stroke_width=2, stroke_fill="black")
        overview.save(overview_path)
    records.append({"path": str(overview_path), "role": "clone_overview",
                    "uid": panel.get("uid"),
                    "document_id": (panel.get("document") or {}).get("id"),
                    "boxes": [list(b) for b in boxes]})
    return {
        "type": "within_panel_regions",
        "panel_uid": panel.get("uid"),
        "regions": [{"candidate": candidate, "region_role": region.get("role"),
                     "bbox": list(box), "attachment_role": f"clone_region_{candidate.lower()}"}
                    for candidate, region, box in zip(("A", "B"), regions, boxes)],
        "note": "A and B are measured regions inside the same panel; the overview is context.",
        "images": records,
    }


def local_regions(packet: dict, destination: Path) -> dict:
    import numpy as np
    from PIL import Image

    from .match_control import measure_control

    panels = packet["panels"]
    stats = packet.get("measurements") or {}
    if packet.get("detector_kind") == "intra_panel_clone":
        return _clone_regions(packet, destination)
    if len(panels) != 2 or not stats.get("affine"):
        return {"note": "No two-panel affine available; inspect the original panels", "images": []}
    images = [Image.open(p["path"]).convert("RGB") for p in panels]
    from .channel_merge import measure
    from .text_regions import support_eligibility, TextExclusionIncomplete
    try:
        channels = [support_eligibility(stats, 'channels', side).valid() for side in ('a','b')]
        controls = [support_eligibility(stats, 'match_control', side).valid() for side in ('a','b')]
    except TextExclusionIncomplete as exc:
        return dict(status='incomplete', note=f'Retained text eligibility unavailable: {exc}', images=[])
    channel_comparison = measure(*(np.array(im) for im in images), stats["affine"],
                                 flip=bool(stats.get("flip")), valid_a=channels[0], valid_b=channels[1])
    control = measure_control(
        *(np.array(im.convert("L")) for im in images),
        stats["affine"],
        stats.get("inlier_box_b"),
        flip=bool(stats.get("flip")), valid_a=controls[0], valid_b=controls[1],
    )
    control.pop("measured_at", None)
    key = hashlib.sha256(
        json.dumps(
            {"sha": [p["sha256"] for p in panels], "control": control,
             "channel_comparison": channel_comparison}, sort_keys=True
        ).encode()
    ).hexdigest()
    out = destination / key
    out.mkdir(parents=True, exist_ok=True)
    crops = []
    if channel_comparison.get("component_candidate") or channel_comparison.get("gray_candidate"):
        # Native, unaligned components supplement the originals. Their roles
        # are explicit so they cannot be mistaken for additional specimens.
        color_side = "b" if (channel_comparison.get("component_candidate") or channel_comparison.get("gray_candidate")) == "A" else "a"
        color_image = images[1 if color_side == "b" else 0]
        for component, name in zip(color_image.split(), ("red", "green", "blue")):
            path = out / f"candidate_{color_side}_{name}_component.png"
            if not path.exists():
                component.save(path)
            crops.append({"path": str(path),
                          "role": f"Derived {name} component of candidate {color_side.upper()}; not a new specimen"})
    for im, side in zip(images, ("a", "b")):
        box = control.get(f"agree_box_{side}")
        if not box:
            continue
        x0, y0, x1, y1 = box
        box = (
            max(0, int(x0)),
            max(0, int(y0)),
            min(im.width, int(x1 + 1)),
            min(im.height, int(y1 + 1)),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        path = out / f"localized_{side}.png"
        if not path.exists():
            im.crop(box).save(path)
        crops.append(
            {
                "path": str(path),
                "role": f"Localized crop from candidate {side.upper()}",
                "box": list(box),
            }
        )
    return {
        "note": "Largest locally agreeing region. It may be labels or layout; inspect its CONTENT. "
        "These crops alone do not establish duplication.",
        "control": control,
        "channel_comparison": channel_comparison,
        "images": crops,
    }
