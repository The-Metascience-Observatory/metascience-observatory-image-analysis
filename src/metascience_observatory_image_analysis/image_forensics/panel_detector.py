"""Learned panel detector: sub-panel boxes AND a panel TYPE from one ONNX model.

WHAT IT IS. A YOLOv5x6 fine-tuned by J.P. Cardenuto on 3,236 CC-licensed
biomedical figures (32,507 panels) with five classes -- Blots, Graphs,
Microscopy, Body Imaging, Flow Cytometry -- reporting mAP@0.5 = 0.95 on 600
held-out figures (Cardenuto, Moreira, Rocha 2024, PLoS ONE 19(10): e0312666;
source repo github.com/researchintegrity/panel-extractor). It fills two gaps
`panels.segment_gray` cannot: nested or irregular montages (MEASURED
2026-09-11 on the source repo's `fig3.png`: the gutter splitter leaves two 2x2
micrograph blocks unsplit because recursion stops at depth 2, and refuses
`fig1.png` because sparse bar charts fail the 5% ink test), and a panel TYPE,
which nothing in this package produced before.

WHAT IT IS NOT. Not the source repo's code. That is AGPL-3.0 glue over a
GPL-3.0 YOLOv5 snapshot and none of it is imported here: the operator exports
the checkpoint ONCE to ONNX (`scripts/export_panel_detector_onnx.py`, run from
the panel-extractor checkout, never shipped in the wheel) and this module runs
the graph with onnxruntime using its own letterbox, decode, NMS, merge and
rescale. The model file is operator-supplied data, located by
`METASCIENCE_PANEL_DETECTOR_ONNX` or an explicit path, never downloaded here.

THE OUTPUT SHAPE IS `segment_gray`'s, PLUS TYPES. `detect_panels` returns
`{"boxes": [(r0, c0, r1, c1)], "segmentation_uncertain", "reason"}` in the
parent's pixel space exactly as the gutter splitter does, so `segment_panel`
consumes either, plus `classes` / `confidences` aligned with `boxes`,
`class_names` READ FROM THE MODEL FILE (the 4-class variant's class list is
documented nowhere, so nothing here hardcodes one), `weights_sha256`, and
`model_id`. The same self-checks apply -- fewer than two boxes is "one
panel", more than `MAX_SUBPANELS` or coverage under `MIN_COVERAGE` is a
FAILED split reported as `segmentation_uncertain` -- because the governing
bias is unchanged: a missed split is safe, an invented one manufactures
evidence.

ONE NEW HAZARD, NAMED. Learned boxes may OVERLAP (an inset chart inside a
micrograph, two detections straddling a gutter). Two crops that share pixels
match each other trivially, so `n_overlapping_pairs` is reported here and the
detector's pair filters refuse same-parent crops whose `crop_box`es intersect.
Same-CLASS overlaps beyond `MERGE_FRAC` are merged first, as the source did.

ABSENCE IS NOT A RESULT. `panel_detector_status()` follows
`panels.panel_engine_status()`: probes return a reason and never raise, and a
caller that asked for the learned detector on a machine without it must
REFUSE the paper, not fall back to gutters under the same flags.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

ENV_VAR = "METASCIENCE_PANEL_DETECTOR_ONNX"
SEGMENTER = "learned"

#: Reference post-processing thresholds from the source's `extract.py`.
CONF_THRES = 0.4
IOU_THRES = 0.4
MAX_DET = 300
#: Same-class boxes whose intersection exceeds this fraction of EITHER box are
#: one panel (the source's `join_overlapping_figures`, rectangle arithmetic).
MERGE_FRAC = 0.4
PAD_COLOR = 114
DEFAULT_INPUT_SIZE = 640

#: Self-check constants. The size floor is SCALE-RELATIVE (see
#: `min_panel_side`); `MAX_SUBPANELS` and `MIN_COVERAGE` deliberately DIFFER
#: from the gutter splitter's 16 / 0.60, and
#: were set by reading 40 Masliah montages on 2026-09-11:
#:   * the gutter's 16-box cap exists because a projection profile describing
#:     TEXTURE yields many boxes; a detector box at confidence >= 0.4 is not
#:     texture. Two of the 40 were refused at 16 and both were real figures
#:     (a 22-micrograph grid; two 4x4 micrograph blocks beside ~60 atlas
#:     schematics, 71 boxes). 64 bounds the sibling-pair explosion
#:     (C(64,2) = 2,016) and still refuses that outlier -- by design, said.
#:   * the gutter's 60% coverage floor says "a split discarding most of its
#:     input described texture"; a learned box EXCLUDES captions, axis labels
#:     and page text by construction, so five refusals at 21-48% were all
#:     correct boxes on white-heavy figures (a bar chart above two Western
#:     blots at 23%). 10% keeps only the degenerate case of a few tiny boxes
#:     on a text page.
#: THE SIZE FLOOR, relative to the figure it was found in.
#:
#: It was an absolute 100 px, equal to the gutter splitter's
#: `panels._SEG_MIN_PANEL_SIDE` and pinned to it by test. The two are not the
#: same claim: the gutter's 100 px says "a BAND this narrow in a projection
#: profile is not a panel", while this one judges a box the MODEL returned at
#: confidence >= 0.4. Keeping them equal was tidiness, not reasoning.
#:
#: An absolute pixel count is a statement about resolution, not about
#: figures. `docs/datasets/panels600.md` measured what it costs: 53.6% of
#: that set's 4,888 annotated boxes -- and 93.9% of its Blots, median side
#: 26 px -- have a side under 100 px, so neither splitter can return them by
#: construction, and the file has said since 2026-09-12 that "a scale-
#: relative gate is the obvious next experiment". MEASURED 2026-09-14 on
#: `10.1242/jcs.113191` Figure 2, where that experiment arrived as a real
#: miss: the detector returns 17 detections at 0.96-0.97 confidence,
#: INCLUDING all twelve of the figure's micrographs, and 100 px kept five --
#: the bar charts. The micrographs are about 85 x 113 px in a 926 px figure,
#: and one of the duplications PubPeer documents in that paper lies between
#: two of them, so the pair could not be formed at all.
#:
#: The floor is now the larger of an absolute `MIN_PANEL_SIDE_PX` and
#: `MIN_PANEL_SIDE_FRAC` of the figure's LONG side. At 5% the two agree at
#: 2,000 px, so nothing changes for a full-resolution embedded stream; below
#: that the floor follows the figure, and the absolute bound stops a
#: thumbnail yielding 20 px boxes. `MAX_SUBPANELS` still caps the
#: sibling-pair explosion and `MIN_COVERAGE` the degenerate text page.
MIN_PANEL_SIDE_PX = 40
MIN_PANEL_SIDE_FRAC = 0.05


def min_panel_side(height: int, width: int) -> int:
    """The smallest side a kept box may have in a `height` x `width` figure."""
    return max(MIN_PANEL_SIDE_PX,
               int(round(MIN_PANEL_SIDE_FRAC * max(int(height), int(width)))))


MAX_SUBPANELS = 64
MIN_COVERAGE = 0.10
#: A single box covering at least this fraction of the image types the WHOLE
#: panel; a smaller lone box says only "one panel here", nothing about kind.
WHOLE_PANEL_MIN_FRAC = 0.80

INSTALL_HINT = ("pip install onnxruntime; export the weights per "
                "docs/panel_detector_weights.md; set " + ENV_VAR +
                " (or pass --panel-detector-onnx)")


# ---------------------------------------------------------------------------
# Probes and status (never raise)
# ---------------------------------------------------------------------------

def resolve_weights_path(explicit: str | Path | None = None) -> Path | None:
    raw = str(explicit) if explicit else os.environ.get(ENV_VAR, "")
    return Path(raw).expanduser() if raw else None


def _probe_onnxruntime() -> str:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "the `onnxruntime` Python package is not installed"
    return ""


def _probe_weights(path: Path | None) -> str:
    if path is None:
        return (f"no panel-detector model configured ({ENV_VAR} unset and no "
                "--panel-detector-onnx given)")
    if not path.is_file():
        return f"panel-detector model file not found: {path}"
    if path.suffix.lower() != ".onnx":
        return f"panel-detector model is not an .onnx file: {path.name}"
    return ""


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def weights_sha256(path: Path) -> str:
    """Streamed sha256 of the model file, cached by (path, size, mtime)."""
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    hit = _SHA_CACHE.get(key)
    if hit:
        return hit
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def panel_detector_status(weights_path: str | Path | None = None) -> dict[str, Any]:
    """Is the learned detector usable HERE, and if not, why and what it costs.

    Same contract as `panels.panel_engine_status()`: returned, not raised;
    reported verbatim in refusals so "no detector here" is never read as
    "one panel, checked".
    """
    path = resolve_weights_path(weights_path)
    reasons = [r for r in (_probe_onnxruntime(), _probe_weights(path)) if r]
    sha = ""
    if not reasons:
        try:
            sha = weights_sha256(path)  # type: ignore[arg-type]
        except OSError as exc:
            reasons.append(f"panel-detector model unreadable: {exc}")
    return {
        "engine": "panel_detector",
        "name": "learned panel detector (ONNX)",
        "available": not reasons,
        "reason": "; ".join(reasons),
        "cost_of_absence": (
            "learned montage splitting and panel typing are unavailable; a "
            "run that asked for them REFUSES rather than silently splitting "
            "on gutters -- a property of this installation, not of the paper"),
        "install": INSTALL_HINT,
        "weights_path": str(path) if path else "",
        "weights_sha256": sha,
    }


# ---------------------------------------------------------------------------
# Session cache
# ---------------------------------------------------------------------------

_SESSIONS: dict[tuple, tuple[Any, dict[str, Any]]] = {}
from contextvars import ContextVar
_ADMITTED_THREADS = ContextVar('panel_inference_threads', default=None)


def _thread_count() -> int:
    """Honour the sweep's per-child thread pin (`OMP_NUM_THREADS`); 0 lets
    onnxruntime choose."""
    admitted = _ADMITTED_THREADS.get()
    if admitted is not None:
        return admitted
    try:
        return max(0, int(os.environ.get("OMP_NUM_THREADS", "0") or 0))
    except ValueError:
        return 0


def _session(path: Path) -> tuple[Any, dict[str, Any]] | tuple[None, str]:
    """(session, meta) for a model file, or (None, reason). Never raises."""
    try:
        sha = weights_sha256(path)
    except OSError as exc:
        return None, f"panel-detector model unreadable: {exc}"
    from ..compute.devices import resolve
    execution = resolve('panel', path)
    from ..compute.contracts import digest
    key = (str(path.resolve()), sha, digest(execution.identity()), _thread_count())
    hit = _SESSIONS.get(key)
    if hit is not None:
        return hit
    try:
        import onnxruntime as ort
    except ImportError:
        return None, _probe_onnxruntime()
    try:
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        threads = _thread_count()
        if threads:
            opts.intra_op_num_threads = threads
        providers = ['CPUExecutionProvider']
        if execution.device.startswith('cuda'):
            from ..compute.devices import cache_root
            import uuid
            profile_dir = cache_root()/'provider-probes'
            profile_dir.mkdir(parents=True, exist_ok=True)
            opts.enable_profiling = True
            opts.profile_file_prefix = str(profile_dir/uuid.uuid4().hex)
            if hasattr(ort, 'preload_dlls'):
                ort.preload_dlls()
            opts.inter_op_num_threads = 1
            providers = [('CUDAExecutionProvider', {
                'device_id': int(execution.device.split(':')[1]), 'use_tf32': 0,
                'gpu_mem_limit':int(os.environ.get('METASCIENCE_WORKER_DEVICE_BYTES',str(2**63-1))),
                'cudnn_conv_algo_search': 'HEURISTIC', 'cudnn_conv_use_max_workspace': '0',
                'arena_extend_strategy': 'kSameAsRequested'}), 'CPUExecutionProvider']
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        if execution.device.startswith('cuda') and 'CUDAExecutionProvider' not in sess.get_providers():
            raise RuntimeError('CUDA requested but ONNX session selected only CPU')
    except Exception as exc:  # noqa: BLE001 -- one reason string, no raise
        return None, f"onnxruntime could not load {path.name}: {type(exc).__name__}: {exc}"
    custom = dict(sess.get_modelmeta().custom_metadata_map or {})
    try:
        names = json.loads(custom.get("names", ""))
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("names is not a non-empty list of strings")
    except (ValueError, TypeError) as exc:
        return None, (f"{path.name} carries no usable class names in its ONNX "
                      f"metadata ({exc}); class names are read from the model, "
                      "never assumed -- re-export with scripts/export_panel_detector_onnx.py")
    shape = sess.get_inputs()[0].shape
    size = DEFAULT_INPUT_SIZE
    try:
        if isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] == shape[3]:
            size = int(shape[2])
    except (IndexError, TypeError):
        pass
    meta = {
        "class_names": names,
        "execution": execution.record(),
        "input_size": size,
        "input_name": sess.get_inputs()[0].name,
        "stride": int(custom.get("stride", "64") or 64),
        "weights_sha256": sha,
        "model_id": f"{path.name}:{sha[:12]}",
        "source_pt_sha256": custom.get("source_pt_sha256", ""),
        "providers": list(sess.get_providers()),
    }
    _SESSIONS[key] = (sess, meta)
    return sess, meta


# ---------------------------------------------------------------------------
# Pre/post-processing (pure numpy + cv2)
# ---------------------------------------------------------------------------

def letterbox_square(rgb: np.ndarray, size: int = DEFAULT_INPUT_SIZE,
                     color: int = PAD_COLOR) -> tuple[np.ndarray, float, int, int]:
    """Resize to fit a size x size canvas, pad grey, centred.

    Returns (canvas, r, left, top): `r` is the scale applied and `left`/`top`
    the ACTUAL integer offsets used, which `rescale_boxes` must subtract --
    recomputing them from shapes (as the reference `scale_coords` did) is a
    half-pixel bug waiting to happen. The source's `auto=True` min-rectangle
    padding is deliberately NOT reproduced: the exported graph has a static
    square input, so every image is padded to the full square.
    """
    import cv2
    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) \
        if (nw, nh) != (w, h) else rgb
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def _box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box (4,) against many (n,4), xyxy."""
    ix0 = np.maximum(a[0], b[:, 0]); iy0 = np.maximum(a[1], b[:, 1])
    ix1 = np.minimum(a[2], b[:, 2]); iy1 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def _nms(xyxy: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Greedy class-agnostic NMS; indices kept, highest score first."""
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        iou = _box_iou(xyxy[i], xyxy[rest])
        order = rest[iou <= iou_thres]
    return keep


def decode_raw(raw: np.ndarray, conf_thres: float = CONF_THRES,
               iou_thres: float = IOU_THRES, max_det: int = MAX_DET
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyxy (n,4) letterbox px, conf (n,), cls (n,)) from the model output.

    Mirrors the reference NMS: objectness threshold first, confidence =
    objectness x best class score, that product thresholded again, then
    class-AGNOSTIC greedy suppression at `iou_thres` (so classes do not even
    separate boxes; an inset of another class can be suppressed -- counted
    downstream, not hidden).
    """
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim == 3:
        x = x[0]
    if x.ndim != 2 or x.shape[1] < 6:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64))
    x = x[x[:, 4] > conf_thres]
    if not len(x):
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64))
    cls_scores = x[:, 5:] * x[:, 4:5]
    cls = cls_scores.argmax(1)
    conf = cls_scores[np.arange(len(x)), cls]
    keep = conf > conf_thres
    x, cls, conf = x[keep], cls[keep], conf[keep]
    xyxy = np.stack([x[:, 0] - x[:, 2] / 2, x[:, 1] - x[:, 3] / 2,
                     x[:, 0] + x[:, 2] / 2, x[:, 1] + x[:, 3] / 2], 1)
    idx = _nms(xyxy, conf, iou_thres)[:max_det]
    return xyxy[idx], conf[idx], cls[idx].astype(np.int64)


def merge_same_class(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray,
                     frac: float = MERGE_FRAC
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union same-class boxes whose intersection exceeds `frac` of EITHER
    box's area, to a fixpoint; the union keeps the LOWER confidence (as the
    source did). Different classes are never merged."""
    boxes = [list(map(float, b)) for b in xyxy]
    confs = [float(c) for c in conf]
    clss = [int(c) for c in cls]
    changed = True
    while changed:
        changed = False
        n = len(boxes)
        for i in range(n):
            for j in range(i + 1, n):
                if clss[i] != clss[j]:
                    continue
                a, b = boxes[i], boxes[j]
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
                area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
                if inter / area_a > frac or inter / area_b > frac:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3])]
                    confs[i] = min(confs[i], confs[j])
                    del boxes[j], confs[j], clss[j]
                    changed = True
                    break
            if changed:
                break
    return (np.asarray(boxes, np.float32).reshape(-1, 4),
            np.asarray(confs, np.float32), np.asarray(clss, np.int64))


def rescale_boxes(xyxy: np.ndarray, r: float, left: int, top: int,
                  h: int, w: int) -> np.ndarray:
    """Letterbox px -> original image px, clipped and rounded, as int xyxy."""
    out = np.asarray(xyxy, np.float64).copy().reshape(-1, 4)
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / r
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / r
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, h)
    return np.rint(out).astype(np.int64)


def count_overlapping_pairs(boxes: list[tuple[int, int, int, int]]) -> int:
    """Pairs of (r0,c0,r1,c1) boxes with a positive-area intersection."""
    n = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                n += 1
    return n


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _result(boxes, uncertain: bool, reason: str, **extra) -> dict[str, Any]:
    out: dict[str, Any] = {"boxes": boxes, "segmentation_uncertain": uncertain,
                           "reason": reason, "segmenter": SEGMENTER,
                           "classes": [], "confidences": []}
    out.update(extra)
    return out


def detect_panels(rgb: np.ndarray, weights_path: str | Path | None = None, *,
                  conf_thres: float = CONF_THRES, iou_thres: float = IOU_THRES,
                  merge_frac: float = MERGE_FRAC) -> dict[str, Any]:
    """Run panel inference inside the same CPU/RAM admission as other models."""
    from ..compute.devices import resolve
    from ..compute.execution import in_worker
    options = dict(conf_thres=conf_thres, iou_thres=iou_thres, merge_frac=merge_frac)
    try:
        # GPU workers already hold admission. CPU callers must not let ONNX's
        # default session independently claim every core in each paper process.
        if in_worker() or resolve('panel', weights_path).device != 'cpu':
            return _detect_panels_impl(rgb, weights_path, **options)
        from .image_resources import stage_slots
        from ..compute.leases import HostLeases
        import psutil
        with stage_slots(min(4, _thread_count() or 4), 512*1024**2) as threads:
            token = _ADMITTED_THREADS.set(threads)
            try:
                return _detect_panels_impl(rgb, weights_path, **options)
            finally:
                _ADMITTED_THREADS.reset(token)
                HostLeases().resident(f'panel-{os.getpid()}', os.getpid(),
                                      psutil.Process().memory_info().rss)
    except Exception as exc:
        return _result([], True, f'panel execution unavailable: {type(exc).__name__}: {exc}',
                       unavailable=True)


def _detect_panels_impl(rgb: np.ndarray, weights_path: str | Path | None = None, *,
                  conf_thres: float = CONF_THRES, iou_thres: float = IOU_THRES,
                  merge_frac: float = MERGE_FRAC) -> dict[str, Any]:
    """Boxes (r0, c0, r1, c1) and types for one RGB image; never raises.

    See the module docstring for the shape. `detections` always carries the
    post-NMS, post-merge boxes BEFORE the self-checks, so a discarded split
    stays auditable; `n_overlapping_pairs` counts kept boxes that intersect.
    """
    path = resolve_weights_path(weights_path)
    reason = _probe_weights(path)
    if reason:
        return _result([], True, reason + " -- nothing was detected", unavailable=True)
    from ..compute.execution import in_worker, run
    from ..compute.devices import resolve
    try:
        execution = resolve('panel', path)
        if execution.device != 'cpu' and not in_worker():
            import tempfile
            with tempfile.TemporaryDirectory(prefix='panel-inference-') as directory:
                image = Path(directory)/'rgb.npy'
                np.save(image, rgb, allow_pickle=False)
                payload = run('panel', {'path': str(image), 'weights': str(path),
                              'options': {'conf_thres': conf_thres, 'iou_thres': iou_thres,
                                          'merge_frac': merge_frac}}, execution=execution)
                return {**payload['result'], 'compute': payload['compute']}
    except Exception as exc:
        return _result([], True, f'accelerator unavailable: {type(exc).__name__}: {exc}', unavailable=True)
    sess, meta = _session(path)  # type: ignore[arg-type]
    if sess is None:
        return _result([], True, f"{meta} -- nothing was detected", unavailable=True)
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return _result([], True, "input is not a non-empty H x W x 3 RGB array; "
                       "nothing was detected", **_meta_fields(meta))
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    whole = [(0, 0, h, w)]
    t0 = time.perf_counter()
    try:
        canvas, r, left, top = letterbox_square(rgb, meta["input_size"])
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = sess.run(None, {meta["input_name"]: np.ascontiguousarray(x)})[0]
        if meta.get('execution', {}).get('device', '').startswith('cuda') and 'operator_placement' not in meta:
            from collections import Counter
            profile = Path(sess.end_profiling())
            try:
                events = json.loads(profile.read_text())
                placement = Counter(e.get('args', {}).get('provider') for e in events
                                    if e.get('cat') == 'Node' and e.get('args', {}).get('provider'))
                if not placement.get('CUDAExecutionProvider'):
                    raise RuntimeError('ONNX ran no CUDA operators; GPU execution unverified')
                meta['operator_placement'] = dict(placement)
            finally:
                profile.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001 -- said, never raised
        return _result(whole, True,
                       f"inference failed ({type(exc).__name__}: {exc}); returned "
                       "UNSPLIT, panel-level coverage of this image is unknown",
                       **_meta_fields(meta))
    seconds = time.perf_counter() - t0
    xyxy, conf, cls = decode_raw(raw, conf_thres, iou_thres)
    xyxy, conf, cls = merge_same_class(xyxy, conf, cls, merge_frac)
    px = rescale_boxes(xyxy, r, left, top, h, w)
    names = meta["class_names"]
    dets = []
    for (x0, y0, x1, y1), c, k in zip(px.tolist(), conf.tolist(), cls.tolist()):
        dets.append({"box": [y0, x0, y1, x1], "class": names[k] if k < len(names) else str(k),
                     "confidence": round(float(c), 4)})
    common = dict(_meta_fields(meta), detections=dets, seconds=round(seconds, 3))

    side_floor = min_panel_side(h, w)
    kept = [d for d in dets if d["box"][2] - d["box"][0] >= side_floor
            and d["box"][3] - d["box"][1] >= side_floor]
    if len(kept) < 2:
        if len(kept) == 1:
            b = kept[0]["box"]
            frac = (b[2] - b[0]) * (b[3] - b[1]) / float(h * w)
            if frac >= WHOLE_PANEL_MIN_FRAC:
                return _result(whole, False,
                               f"one {kept[0]['class']} panel covering {frac:.0%} "
                               "of the image; one panel",
                               classes=[kept[0]["class"]],
                               confidences=[kept[0]["confidence"]], **common)
            return _result(whole, False,
                           f"one box ({kept[0]['class']}, {frac:.0%} of the image) "
                           "-- too small to type the whole image; one panel", **common)
        return _result(whole, False,
                       f"{len(dets)} detection(s), none at least {side_floor} px "
                       f"on both sides ({MIN_PANEL_SIDE_FRAC:.0%} of this "
                       f"{max(h, w)} px figure, floor {MIN_PANEL_SIDE_PX}); "
                       "one panel", **common)
    if len(kept) > MAX_SUBPANELS:
        return _result(whole, True,
                       f"{len(kept)} sub-panels exceeds any credible figure grid "
                       f"({MAX_SUBPANELS}); returned UNSPLIT, panel-level coverage "
                       "of this image is unknown", **common)
    boxes = [tuple(int(v) for v in d["box"]) for d in kept]
    coverage = sum((r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in boxes) / float(h * w)
    # Overlaps inflate the coverage sum; a union would be exact but this is a
    # self-check on "did the boxes describe most of the figure", where the
    # inflation only ever helps a split that is about to be refused anyway.
    if coverage < MIN_COVERAGE:
        return _result(whole, True,
                       f"kept sub-panels cover {coverage:.0%} of the parent "
                       f"(< {MIN_COVERAGE:.0%}); a split that discards most of its "
                       "input is not trusted -- returned UNSPLIT, panel-level "
                       "coverage of this image is unknown", **common)
    return _result(boxes, False, f"split into {len(boxes)} sub-panels",
                   classes=[d["class"] for d in kept],
                   confidences=[d["confidence"] for d in kept],
                   coverage=round(coverage, 3),
                   n_overlapping_pairs=count_overlapping_pairs(boxes), **common)


def _meta_fields(meta: dict[str, Any]) -> dict[str, Any]:
    return {"class_names": list(meta["class_names"]),
            "weights_sha256": meta["weights_sha256"], "model_id": meta["model_id"],
            "execution": meta.get("execution"), "providers": meta.get("providers"),
            "operator_placement": meta.get("operator_placement")}


def load_rgb(path: str | Path) -> tuple[np.ndarray | None, str]:
    """(H x W x 3 uint8 RGB via PyMuPDF, "") or (None, why not).

    The reason travels with the None: a PNG that cannot be decoded is a
    different fact from one that decoded to nothing, and the record that
    ends up saying "nothing was detected" has to be able to say which.
    """
    try:
        import fitz
    except ImportError:
        return None, "PyMuPDF is not installed"
    try:
        pix = fitz.Pixmap(str(path))
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        if pix.n != 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        return np.ascontiguousarray(arr[:, :, :3]), ""
    except Exception as exc:  # noqa: BLE001 -- said in the reason, never dropped
        return None, f"{type(exc).__name__}: {exc}"


def detect_panels_png(path: str | Path, weights_path: str | Path | None = None,
                      **kw) -> dict[str, Any]:
    rgb, why = load_rgb(path)
    if rgb is None:
        return _result([], True, f"{Path(path).name} could not be decoded to RGB "
                       f"({why}); nothing was detected")
    return detect_panels(rgb, weights_path, **kw)
