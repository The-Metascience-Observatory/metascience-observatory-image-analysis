"""The tile splitter for the corpus preparation lane: a D-FINE detector run as
a native TensorRT engine (`scripts/panel_split/`, trained 2026-11-23).

Corpus lane only. It is NOT the detector's splitter (`panel_detector.py`), is
outside `retain.FINGERPRINT_FILES`, and changes no per-paper answer. A shard
prepared with it records `splitter` (this module's `identity()`), so shards of
the two splitters are never mistaken for each other.

The engine is operator-supplied, built by `scripts/panel_split/trt_native.py`
(read the TENSORRT block in `export_dfine_onnx.py` first: TensorRT 10.16, three
marked value tensors, decoder in fp32, and a check against onnxruntime CPU after
every build). It is tied to the GPU and the TensorRT release that built it.
One process cannot load two TensorRT releases, so a lane process using this
splitter must not also open onnxruntime's TensorRT provider (the current
splitter's `trt_*` modes): `corpus_prep` builds one or the other.

What the model returns and what the lane keeps:
- 300 scored boxes per figure, five classes (`CLASS_NAMES`, the training order).
- Kept: score >= `SCORE_FLOOR`, best first, dropping a box that overlaps a kept
  one at IoU >= `DUPLICATE_IOU` whatever its class (`postprocess.clean`,
  `iou0.7`, chosen on validation figures), then boxes whose shorter side is
  under `MIN_SIDE_PX`.
- Nothing kept: ONE untyped box, the whole figure, as the current splitter
  returns. The lane's not-a-photograph probe then decides on it.
- One box kept: that box, typed. (The current splitter returns the whole figure
  there; this model returned 70 of 70 single-tile test figures as one box.)
"""
from __future__ import annotations

import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

NAME = "dfine_tiles"
CLASS_NAMES = ("Blots", "Graphs", "Microscopy", "Body Imaging", "Flow Cytometry")
SCORE_FLOOR = 0.5
DUPLICATE_IOU = 0.7
#: A blot strip is a tile and is often 20-40 px tall; the current splitter's
#: floor (40 px or 5% of the long side) removes most of them.
MIN_SIDE_PX = 24
RUNTIME_ENV = "METASCIENCE_SPLITTER_RUNTIME"
_OUTPUTS = ("labels", "boxes", "scores")


class SplitterUnavailable(RuntimeError):
    """No usable engine. Never read as "the figure has no panels"."""


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def select(labels, boxes, scores, height: int, width: int, *, floor: float = SCORE_FLOOR,
           duplicate_iou: float = DUPLICATE_IOU, min_side: int = MIN_SIDE_PX
           ) -> tuple[list[tuple[int, int, int, int]], list[str], list[float], int]:
    """(boxes as (row0, col0, row1, col1), class names, scores, boxes dropped
    as too small) from one figure's raw output; `boxes` are x0, y0, x1, y1."""
    order = sorted((i for i in range(len(scores)) if scores[i] >= floor), key=lambda i: -scores[i])
    kept: list[int] = []
    for i in order:
        if not any(_iou(boxes[i], boxes[j]) >= duplicate_iou for j in kept):
            kept.append(i)
    out_boxes, classes, confs, small = [], [], [], 0
    for i in kept:
        x0, y0, x1, y1 = (float(v) for v in boxes[i])
        c0, c1 = max(0, int(round(x0))), min(int(width), int(round(x1)))
        r0, r1 = max(0, int(round(y0))), min(int(height), int(round(y1)))
        if min(r1 - r0, c1 - c0) < min_side:
            small += 1
            continue
        k = int(labels[i])
        out_boxes.append((r0, c0, r1, c1))
        classes.append(CLASS_NAMES[k] if 0 <= k < len(CLASS_NAMES) else str(k))
        confs.append(round(float(scores[i]), 4))
    return out_boxes, classes, confs, small


class _Engine:
    """One execution context; callers hold the detector's lock."""

    def __init__(self, path: Path, runtime: str):
        if runtime and runtime not in sys.path:
            sys.path.insert(0, runtime)
        try:
            import tensorrt_bindings as trt
        except ImportError as exc:
            raise SplitterUnavailable(
                f"tensorrt_bindings is not importable ({exc}); set ${RUNTIME_ENV} or --splitter-runtime to "
                "the folder that holds it, and put its tensorrt_libs on LD_LIBRARY_PATH") from exc
        import torch
        self.torch = torch
        self.version = trt.__version__
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise SplitterUnavailable(f"{path} is not an engine TensorRT {trt.__version__} on this GPU can load")
        self.engine, self.context = engine, engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        if sorted(self.inputs) != ["images", "orig_target_sizes"] or any(n not in names for n in _OUTPUTS):
            raise SplitterUnavailable(f"{path} is not a D-FINE splitter engine (tensors: {names})")
        kinds = {trt.float32: torch.float32, trt.int64: torch.int64, trt.int32: torch.int32,
                 trt.float16: torch.float16, trt.bool: torch.bool}
        self.buffers = {}
        for n in names:
            self.buffers[n] = torch.empty(tuple(engine.get_tensor_shape(n)), dtype=kinds[engine.get_tensor_dtype(n)],
                                          device="cuda")
            self.context.set_tensor_address(n, self.buffers[n].data_ptr())
        batch, _, self.height, self.width = self.buffers["images"].shape
        if batch != 1:
            raise SplitterUnavailable(f"{path} was built for batch {batch}; the lane needs the batch-1 engine")
        self.stream = torch.cuda.Stream()

    def __call__(self, images: np.ndarray, sizes: np.ndarray):
        self.buffers["images"].copy_(self.torch.from_numpy(images))
        self.buffers["orig_target_sizes"].copy_(self.torch.from_numpy(sizes))
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT refused to run the splitter engine")
        self.stream.synchronize()
        return tuple(self.buffers[n][0].cpu().numpy() for n in _OUTPUTS)


class Detector:
    """`detect(rgb) -> result` for `corpus_prep.prepare_chunk`, shared by threads."""

    def __init__(self, engine_path: str | Path, runtime: str = "", *, infer: Optional[Callable] = None,
                 input_size: tuple[int, int] = (960, 960)):
        self.path = Path(engine_path)
        self.runtime = runtime or os.environ.get(RUNTIME_ENV, "")
        self._infer = infer                     # tests supply raw output without a GPU
        self._engine: Optional[_Engine] = None
        self._lock = threading.Lock()
        self._size = input_size                 # (height, width); read from the engine when it loads
        self.sha256 = ""
        if infer is None:
            if not self.path.is_file():
                raise SplitterUnavailable(f"no splitter engine: {self.path} is not a file")
            digest = hashlib.sha256()
            with open(self.path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(block)
            self.sha256 = digest.hexdigest()

    def identity(self) -> dict:
        return {"splitter": NAME, "engine_sha256": self.sha256,
                "tensorrt": self._engine.version if self._engine else None,
                "input": list(self._size), "class_names": list(CLASS_NAMES), "score_floor": SCORE_FLOOR,
                "duplicate_iou": DUPLICATE_IOU, "min_side_px": MIN_SIDE_PX}

    def _raw(self, rgb: np.ndarray):
        from PIL import Image
        if self._infer is None and self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = _Engine(self.path, self.runtime)
                    self._size = (self._engine.height, self._engine.width)
        h, w = rgb.shape[:2]
        # Plain bilinear resize to the input square, RGB in [0, 1]: what the model was trained and scored with.
        small = Image.fromarray(rgb).resize((self._size[1], self._size[0]), Image.BILINEAR)
        images = np.ascontiguousarray(np.asarray(small, dtype=np.float32).transpose(2, 0, 1)[None] / 255)
        sizes = np.array([[w, h]], dtype=np.int64)
        if self._infer is not None:
            return self._infer(images, sizes)
        with self._lock:
            return self._engine(images, sizes)

    def __call__(self, rgb: np.ndarray) -> dict:
        h, w = rgb.shape[:2]
        labels, boxes, scores = self._raw(rgb)
        kept, classes, confs, small = select(labels, boxes, scores, h, w)
        common = {"class_names": list(CLASS_NAMES), "model_id": f"{NAME}:{self.sha256[:12]}",
                  "segmentation_uncertain": False, "boxes_too_small": small}
        if not kept:
            return {"boxes": [(0, 0, h, w)], "classes": [], "confidences": [], **common}
        return {"boxes": kept, "classes": classes, "confidences": confs, **common}
