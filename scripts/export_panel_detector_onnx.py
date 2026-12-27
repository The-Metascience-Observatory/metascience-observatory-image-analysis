#!/usr/bin/env python
"""One-time export of the ELIS panel-extractor YOLOv5 checkpoint to ONNX.

RUN THIS FROM THE panel-extractor CHECKOUT, NOT FROM THE PACKAGE. It imports
that checkout's GPL-3.0 YOLOv5 snapshot (`models.experimental.attempt_load`)
to unpickle the `.pt`, traces the eval-mode network, and writes a plain ONNX
graph plus a provenance sidecar. The image analysis package
(`metascience_observatory_image_analysis`) never imports anything from here:
it loads the `.onnx` with onnxruntime and does its own pre/post-processing
(`image_forensics/panel_detector.py`). This file lives under `scripts/` and is
NOT shipped in the wheel.

Class names are READ FROM THE CHECKPOINT (`model.names`) and written into the
ONNX `metadata_props` as JSON; the runtime refuses a model without them. The
4-class weights' class list is documented nowhere, which is why nothing here
or downstream hardcodes it.

Usage (from the panel-extractor checkout):

    python <package>/scripts/export_panel_detector_onnx.py \
        --checkout . --weights model_5_class.pt --out <models>/panel_detector_5class.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

IMGSZ = 640
OPSET = 12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(checkout: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except Exception as exc:  # noqa: BLE001 -- provenance, best effort, SAID
        return f"unknown ({type(exc).__name__})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkout", required=True,
                    help="path to the panel-extractor git checkout (has src/models)")
    ap.add_argument("--weights", required=True, help="model_5_class.pt (or 4)")
    ap.add_argument("--out", required=True, help="output .onnx path")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--opset", type=int, default=OPSET)
    ap.add_argument("--check-image", default=None,
                    help="optional RGB image to compare torch vs onnxruntime on")
    args = ap.parse_args()

    checkout = Path(args.checkout).resolve()
    src = checkout / "src"
    if not (src / "models" / "experimental.py").is_file():
        print(f"not a panel-extractor checkout: {src}/models/experimental.py missing",
              file=sys.stderr)
        return 2
    sys.path.insert(0, str(src))

    import numpy as np
    import torch
    from models.experimental import attempt_load  # GPL code, export-time only
    from models.yolo import Detect

    weights = Path(args.weights).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    model = attempt_load(str(weights), map_location="cpu")  # fused, eval, fp32
    names = model.names
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    names = [str(n) for n in names]
    nc = int(model.nc) if hasattr(model, "nc") else len(names)
    if len(names) != nc:
        print(f"class count mismatch: names={names} nc={nc}", file=sys.stderr)
        return 3
    stride = int(model.stride.max())
    if args.imgsz % stride:
        print(f"imgsz {args.imgsz} is not a multiple of stride {stride}", file=sys.stderr)
        return 3
    for m in model.modules():
        if isinstance(m, Detect):
            m.inplace = False       # the non-inplace branch traces cleanly
            m.onnx_dynamic = False
    model.eval()

    class Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x)[0]   # (1, N, 5+nc), sigmoid-decoded xywh+obj+cls

    wrapped = Wrapped(model).eval()
    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        ref = wrapped(dummy)
    n_expected = 3 * sum((args.imgsz // s) ** 2 for s in (8, 16, 32, 64)[: int(model.stride.numel())])
    print(f"names={names} nc={nc} stride={stride} out={tuple(ref.shape)} "
          f"(expected N={n_expected})")
    if tuple(ref.shape) != (1, n_expected, 5 + nc):
        print("unexpected output shape; refusing to export", file=sys.stderr)
        return 3

    export_kwargs = dict(opset_version=args.opset, input_names=["images"],
                         output_names=["output"], do_constant_folding=True)
    try:
        torch.onnx.export(wrapped, dummy, str(out), dynamo=False, **export_kwargs)
    except TypeError:           # older torch without the `dynamo` kwarg
        torch.onnx.export(wrapped, dummy, str(out), **export_kwargs)

    import onnx
    m = onnx.load(str(out))
    pt_sha = sha256_file(weights)
    meta = {
        "names": json.dumps(names),
        "nc": str(nc),
        "stride": str(stride),
        "input_shape": json.dumps([1, 3, args.imgsz, args.imgsz]),
        "letterbox": "square",
        "normalisation": "rgb/255, no mean/std",
        "source_pt": weights.name,
        "source_pt_sha256": pt_sha,
        "source_repo": "https://github.com/researchintegrity/panel-extractor",
        "source_commit": git_head(checkout),
        "source_license": "AGPL-3.0 (wrapper) over GPL-3.0 YOLOv5 snapshot; "
                          "weights by J.P. Cardenuto (Cardenuto, Moreira, Rocha "
                          "2024, PLoS ONE 19(10): e0312666)",
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "opset": str(args.opset),
        "exporter": Path(__file__).name,
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, str(out))

    # Read the OUTPUT: compare torch with onnxruntime on real pixels.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    if args.check_image:
        import cv2
        img = cv2.cvtColor(cv2.imread(args.check_image), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        r = min(args.imgsz / h, args.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((args.imgsz, args.imgsz, 3), 114, np.uint8)
        top, left = (args.imgsz - nh) // 2, (args.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = img
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    else:
        x = np.random.RandomState(0).rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
    with torch.no_grad():
        t_out = wrapped(torch.from_numpy(x)).numpy()
    o_out = sess.run(None, {"images": x})[0]
    diff = float(np.abs(t_out - o_out).max())
    # Boxes are in PIXEL units (up to imgsz), so judge the gap relative to the
    # largest value rather than as an absolute 1e-3 -- the first export scored
    # 1.04e-3 absolute (relative 1.6e-6) and would have failed a bare cutoff.
    rel = diff / max(1.0, float(np.abs(t_out).max()))
    n_conf = int((o_out[0, :, 4] > 0.4).sum())
    print(f"torch-vs-onnxruntime max abs diff: {diff:.3e} (relative {rel:.2e}); "
          f"cells with objectness>0.4: {n_conf}")

    onnx_sha = sha256_file(out)
    prov = dict(meta, onnx_sha256=onnx_sha, onnx_bytes=out.stat().st_size,
                torch_vs_ort_max_abs_diff=diff, torch_vs_ort_rel_diff=rel,
                names=names)
    (out.with_suffix(out.suffix + ".provenance.json")).write_text(
        json.dumps(prov, indent=2), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) sha256={onnx_sha}")
    return 0 if rel < 1e-4 else 4


if __name__ == "__main__":
    sys.exit(main())
