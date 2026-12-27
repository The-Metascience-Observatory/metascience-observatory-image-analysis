"""Fast text boxes for the corpus lane: where NOT to take keypoints.

Axis labels, panel letters, scale-bar captions and annotations are identical
rendered text, and their keypoints match the same text in unrelated papers.
The within-paper detector masks them with CRAFT (`text_regions.py`), which
runs at ~23 panels/s on an RTX 5090: weeks for the corpus. This module runs a
DB-style detector (PP-OCRv3 English mobile detection, an operator-supplied
ONNX file, never downloaded or shipped) on a whole figure in one call.

MEASURED 2026-11-21 (`scripts/text_detector_bench.py`, `text_mask_effect.py`;
99,151 pilot panels): 983 panels/s; keypoint pairs nominated at score >= 2
fall from 21,294 to 11,442 with an 8 px margin, planted-copy nominations
7,595 -> 7,592 of 9,600. It boxed none of 12 sampled blot panels' bands where
CRAFT boxed 6 and the docTR FAST models 18 of 18 sampled. It MISSES small
labels (single letters, "25 um"), and on 380 of 77,325 typed panels it boxed
more than half the image, which is why `on_text` can ignore a box that covers
too much of a panel.

One fixed input shape per session: onnxruntime's CUDA provider re-plans every
convolution when the shape changes (0.2-1.4 s against 3-5 ms repeated), so a
figure is placed on a 1024 or a 1600 pixel square canvas, never resized to fit
the network unless it exceeds 1600.

Not `text_regions`: no eligibility policy, no archived masks, no stamp flag,
not fingerprinted. It decides which keypoints a retrieval lane stores.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

ENV_VAR = "METASCIENCE_TEXT_DETECTOR_ONNX"
CANONICAL = "en_PP-OCRv3_det_mobile.onnx"
CANVASES = (1024, 1600)     # the two input shapes; a larger figure is reduced to the last
FILL = 128                  # about zero after normalisation
BIN_THRESH, BOX_THRESH, UNCLIP = 0.3, 0.5, 1.6      # RapidOCR's DB post-processing
MARGIN = 8.0                # px around a box in which keypoints are dropped
MAX_PANEL_SHARE = 0.25      # a box covering more of a TYPED panel than this is not text


def model_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "text_detector"


def discover(explicit: str | Path | None = None) -> tuple[Optional[Path], str]:
    """(path, note): an explicit path or the env var, else the named model in
    the models directory. That directory also holds detectors that were
    measured and rejected, so nothing is ever picked by being the only file."""
    if explicit:
        return Path(str(explicit)).expanduser(), ""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return Path(env).expanduser(), f"{ENV_VAR} names {env}"
    path = model_dir() / CANONICAL
    if path.is_file():
        return path, f"discovered {path}"
    return None, f"no model: {ENV_VAR} is unset and {path} does not exist"


def boxes_from_map(prob: np.ndarray, scale: float, width: int, height: int):
    """DB-style boxes of one probability map as float32 (x0, y0, x1, y1) in
    image pixels (the axis-aligned bounds of each unclipped rotated rectangle)
    and their scores. `scale` maps map pixels to image pixels."""
    import cv2
    bitmap = (prob > BIN_THRESH).astype(np.uint8)
    if not bitmap.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    bitmap = cv2.dilate(bitmap, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    mh, mw = prob.shape
    boxes, scores = [], []
    for contour in contours[:1000]:
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 3:
            continue
        pts = cv2.boxPoints(((cx, cy), (w, h), angle))
        x0, y0 = np.clip(np.floor(pts.min(0)).astype(int), 0, [mw - 1, mh - 1])
        x1, y1 = np.clip(np.ceil(pts.max(0)).astype(int), 0, [mw - 1, mh - 1])
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, [np.rint(pts - [x0, y0]).astype(np.int32)], 1)
        score = cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], mask)[0]
        if score < BOX_THRESH:
            continue
        d = w * h * UNCLIP / (2.0 * (w + h))
        if min(w, h) + 2 * d < 5:
            continue
        pts = cv2.boxPoints(((cx, cy), (w + 2 * d, h + 2 * d), angle))
        bx0, bx1 = np.clip([pts[:, 0].min() * scale, pts[:, 0].max() * scale], 0, width)
        by0, by1 = np.clip([pts[:, 1].min() * scale, pts[:, 1].max() * scale], 0, height)
        if bx1 - bx0 <= 3 or by1 - by0 <= 3:
            continue
        boxes.append((bx0, by0, bx1, by1))
        scores.append(score)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return np.asarray(boxes, np.float32), np.asarray(scores, np.float32)


def on_text(xy: np.ndarray, boxes: np.ndarray, *, margin: float = MARGIN,
            panel: Optional[tuple[int, int, int, int]] = None,
            max_share: Optional[float] = None) -> np.ndarray:
    """True for each (x, y) within `margin` of a text box.

    With `panel` = (r0, c0, r1, c1), `xy` is in the PANEL's frame and `boxes`
    in the figure's; a box whose part inside the panel exceeds `max_share` of
    the panel's area is ignored (image content boxed whole, not text).
    """
    xy = np.asarray(xy, np.float32).reshape(-1, 2)
    hit = np.zeros(len(xy), bool)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if not len(xy) or not len(boxes):
        return hit
    if panel is not None:
        r0, c0, r1, c1 = panel
        clipped = np.stack([np.clip(boxes[:, 0], c0, c1), np.clip(boxes[:, 1], r0, r1),
                            np.clip(boxes[:, 2], c0, c1), np.clip(boxes[:, 3], r0, r1)], axis=1)
        area = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = area > 0
        if max_share is not None:
            keep &= area <= max_share * max(1.0, float((r1 - r0) * (c1 - c0)))
        boxes = clipped[keep] - np.float32([c0, r0, c0, r0])
    for x0, y0, x1, y1 in boxes:
        hit |= ((xy[:, 0] >= x0 - margin) & (xy[:, 0] <= x1 + margin)
                & (xy[:, 1] >= y0 - margin) & (xy[:, 1] <= y1 + margin))
    return hit


class TextDetector:
    """The loaded detector: `detector(bgr) -> (boxes, scores)` for one figure.
    Thread-safe; one session per canvas size, built on first use."""

    def __init__(self, path: str | Path, device: str = "cuda"):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.device = device
        self._sessions: dict = {}
        self._lock = threading.Lock()

    def identity(self) -> dict:
        return {"model": self.path.name, "sha256": self.sha256, "canvases": list(CANVASES),
                "bin_thresh": BIN_THRESH, "box_thresh": BOX_THRESH, "unclip": UNCLIP,
                "margin": MARGIN, "max_panel_share": MAX_PANEL_SHARE}

    def _session(self, side: int):
        with self._lock:
            if side not in self._sessions:
                import onnxruntime as ort
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                options.log_severity_level = 3
                if self.device == "cpu":
                    providers, want = ["CPUExecutionProvider"], "CPUExecutionProvider"
                else:
                    import torch  # noqa: F401  (loads the CUDA libraries onnxruntime borrows)
                    if hasattr(ort, "preload_dlls"):
                        ort.preload_dlls()
                    providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC",
                                                            "arena_extend_strategy": "kSameAsRequested"}),
                                 "CPUExecutionProvider"]
                    want = "CUDAExecutionProvider"
                session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
                if session.get_providers()[0] != want:
                    raise RuntimeError(f"text detector runs on {session.get_providers()[0]}, not {want}")
                self._sessions[side] = session
            return self._sessions[side]

    def __call__(self, bgr: np.ndarray):
        import cv2
        h, w = bgr.shape[:2]
        scale = 1.0
        side = next((s for s in CANVASES if max(h, w) <= s - 16), None)
        if side is None:                                  # larger than the largest canvas
            side = CANVASES[-1]
            scale = (side - 16) / float(max(h, w))
            bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        ih, iw = bgr.shape[:2]
        canvas = cv2.copyMakeBorder(bgr, 8, 8, 8, 8, cv2.BORDER_REPLICATE)     # the figure's own edge
        canvas = cv2.copyMakeBorder(canvas, 0, side - ih - 16, 0, side - iw - 16,
                                    cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 127.5, mean=(127.5, 127.5, 127.5))   # BGR, mean/std 0.5
        session = self._session(side)
        prob = session.run(None, {session.get_inputs()[0].name: blob})[0][0, 0]
        boxes, scores = boxes_from_map(prob[8:8 + ih, 8:8 + iw], 1.0 / scale, w, h)
        return boxes, scores
