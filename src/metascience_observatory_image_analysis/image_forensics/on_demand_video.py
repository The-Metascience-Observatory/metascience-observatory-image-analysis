"""Render one saved pair on explicit request; no detector or scientific verdict changes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import review_media as rm


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def supported(item):
    if item.get("detector_kind") != "transformed_match":
        return False, "Videos require a two-panel transformed match."
    panels = item.get("panels") or []
    if len(panels) != 2 or not all(p.get("image") for p in panels):
        return False, "Two saved panel images are required."
    try:
        matrix = np.asarray((item.get("measurements") or {})["affine"], dtype=float)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError("invalid affine")
        if abs(np.linalg.det(matrix[:, :2])) < 1e-12:
            raise ValueError("singular affine")
    except (KeyError, TypeError, ValueError):
        return False, "No usable recorded transformation is available."
    return True, None


def reference_metadata(paper):
    """Resolve citation metadata in the background renderer, never the HTTP request.

    Use this package's independent copy of the website DOI fallback cascade.
    Saved scientific records and the selected finding remain unchanged.
    """
    from ..fetch_metadata_from_doi import fetch_metadata_from_doi

    meta = dict(paper)
    doi = str(meta.get("doi") or "").strip()
    title = str(meta.get("title") or "").strip()
    if title.lower() in {doi.lower(), f"https://doi.org/{doi}".lower()}:
        meta["title"] = None
    required = ("title", "authors", "journal", "year")
    if doi and any(not meta.get(k) for k in required):
        fetched = fetch_metadata_from_doi(doi) or {}
        for key in ("title", "authors", "journal", "year", "volume", "issue", "pages"):
            if not meta.get(key) and fetched.get(key):
                meta[key] = fetched[key]
    if doi and any(not meta.get(k) for k in required):
        raise ValueError("Full reference unavailable from DOI metadata services; retry video generation later")
    return meta


def render(payload_path, output):
    payload = json.loads(Path(payload_path).read_text())
    item = payload["item"]
    allowed, reason = supported(item)
    if not allowed:
        raise ValueError(reason)
    import cv2

    cv2.setNumThreads(1)

    colors = []
    for source in payload["sources"]:
        if file_sha(source["path"]) != source["sha256"]:
            raise ValueError("Saved panel changed before rendering")
        pixels = cv2.imread(source["path"], cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError("Saved panel cannot be decoded")
        colors.append(pixels)
    if len(colors) != 2:
        raise ValueError("Two panel sources are required")
    a, b = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in colors]
    stats = item["measurements"]
    for field, pixels in [("panel_px_a", a), ("panel_px_b", b)]:
        if stats.get(field) and list(stats[field]) != list(pixels.shape[::-1]):
            raise ValueError("Saved panel dimensions do not match recorded geometry")
    animator = rm._load_animator()
    match = rm._match_from_stats(animator, stats, a, b, None)
    if match is None:
        raise ValueError("Recorded transformation could not be used")
    group = {"placements": {p["uid"]: p.get("placements", []) for p in item["panels"]}}
    labels = [rm.panel_label(group, p["uid"]) for p in item["panels"]]
    # Enrich only this DOI, inside the background job, before rendering the card.
    metadata_dir = Path(payload_path).parent
    (metadata_dir / "metadata.json").write_text(json.dumps(reference_metadata(item["paper"])))
    card = rm.title_card_args(metadata_dir, doi=item["paper"].get("doi", ""))
    from . import video_context
    context_frame = video_context.render(payload.get("context", []))
    rm._render_video(
        animator,
        Path(output),
        a,
        b,
        match,
        *labels,
        card=card,
        a_color=colors[0],
        b_color=colors[1],
        thumbnail_path=Path(output).with_suffix(".png"),
        context_frame=context_frame,
    )
    return {"sha256": file_sha(output), "citation": rm._video_stamp(card)}


if __name__ == "__main__":
    # A crashed workbench must not leave an encoder running after its job
    # lease expires. This child owns its process group, including ffmpeg.
    if os.name == "posix" and os.environ.get("METASCIENCE_VIDEO_PARENT_PID"):
        import signal
        import threading
        import time

        parent = int(os.environ["METASCIENCE_VIDEO_PARENT_PID"])

        def watch_parent():
            while os.getppid() == parent:
                time.sleep(1)
            os.killpg(os.getpgrp(), signal.SIGKILL)

        threading.Thread(target=watch_parent, daemon=True).start()
    print(json.dumps(render(sys.argv[1], sys.argv[2])))
