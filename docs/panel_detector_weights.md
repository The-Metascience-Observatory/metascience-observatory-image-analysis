# The learned panel detector: where the model comes from, and what was measured

`image_forensics/panel_detector.py` runs an ONNX export of the ELIS
`panel-extractor` model. This page records the model's provenance, licence,
and the export recipe.

## Provenance

| item | value |
|---|---|
| model | YOLOv5x6 fine-tuned for scientific-figure panel detection (`model_5_class.pt`; a 4-class sibling exists) |
| author | J.P. Cardenuto (RECOD.AI, Institute of Computing, UNICAMP), Sept 2021 |
| paper | Cardenuto JP, Moreira D, Rocha A (2024). *Unveiling scientific articles from paper mills with provenance analysis.* PLoS ONE 19(10): e0312666 |
| training data | 3,236 CC-licensed biomedical figures / 32,507 panels; test 600 figures / 4,888 panels |
| published test metrics | mAP@0.5 = 0.95 overall; Blots 0.995, Graphs 0.98, Microscopy 0.941, Body Imaging 0.859, Flow Cytometry 0.973 (precision/recall table in the source `upm/panel-extractor/README.md`) |
| source repo | https://github.com/researchintegrity/panel-extractor, commit `bdf7a0e34313511a2190cea4a6940ca31e140537` (inference-only refactor of `upm/panel-extractor`) |
| source licence | AGPL-3.0 (the wrapper) over a GPL-3.0 YOLOv5 v5.0-era snapshot (Sept 2021). **None of that code is in this package.** |
| weights download | `gdown --id 1CuSUYUF0uTbcANFRffzoMUllCP8Du-HT` → `panel_extraction_models.zip` (523,185,149 bytes), or DockerHub `phillipecardenuto/panel-detection:latest` |
| `model_5_class.pt` sha256 | `47496d006284f919ceb15c9b638b9fb14bdd1a86188ada6f3e87c1c88465bfaf` (282,913,118 bytes, fp16) |
| `model_4_class.pt` sha256 | `4482659820cf033c43c7dbea6eef2f05fd11d71aaffbb42bb11ea3e87499541a` (282,893,918 bytes) |
| classes, 5-class, **read from the checkpoint** 2026-09-11 | `["Blots", "Graphs", "Microscopy", "Body Imaging", "Flow Cytometry"]` |
| classes, 4-class, **read from the checkpoint** 2026-09-11 | `["Blots", "Graphs", "Microscopy", "Flow Cytometry"]` (documented nowhere upstream; this is the first record of it) |

The model file is **operator-supplied data**. This package never downloads it,
never ships it, and reads the class names from the file's own metadata rather
than assuming them. The licence of the weights follows the source release;
using them here is a decision the operator makes by placing the file. Keep the
file outside this repository (it is ~564 MB and not ours); if it is
ever committed anywhere, that is a git-lfs object, and the sha256 check below
still applies.

## Export recipe (one-time, run FROM the panel-extractor checkout)

```bash
cd /path/to/panel-extractor            # the GPL checkout, NOT this package
python <this-package>/scripts/export_panel_detector_onnx.py \
    --checkout . \
    --weights ~/.local/share/metascience-observatory/models/panel_detector/model_5_class.pt \
    --out     ~/.local/share/metascience-observatory/models/panel_detector/panel_detector_5class.onnx \
    --check-image fig1.png
export METASCIENCE_PANEL_DETECTOR_ONNX=~/.local/share/metascience-observatory/models/panel_detector/panel_detector_5class.onnx
```

The script imports the checkout's `attempt_load` (GPL, export time only),
switches the `Detect` head to its non-inplace branch, traces a wrapper that
returns only the decoded `[1, 25500, 5+nc]` tensor at a **static 640×640**
input, exports with opset 12 (`dynamo=False`), writes the class names, stride,
input shape, letterbox mode, source sha256/commit/licence and export date into
the ONNX `metadata_props`, runs `onnx.checker`, compares torch and
onnxruntime on the check image, and writes `<out>.provenance.json` beside the
model. Exit status 4 means the torch/onnxruntime relative difference exceeded
1e-4.

Measured 2026-09-11 on this machine (Python 3.13, numpy 2.1.3, torch 2.8.0,
onnx 1.19, onnxruntime 1.25.1 CPU):

| export | ONNX sha256 | size | torch vs ORT max abs / relative diff |
|---|---|---|---|
| `panel_detector_5class.onnx` | `831d52392db506f24b6ed0ab6cc91029d00c644dee3544d8038d034bed27ac51` | 564.4 MB | 1.04e-3 / 1.6e-6 |
| `panel_detector_4class.onnx` | `71bf115f52cc0176b8e1353779aba2adbcf7f28ce497fca4eea2483c646f218a` | 564.3 MB | 1.86e-3 / 2.9e-6 |

The 2021 checkpoint unpickled under numpy 2 without a compatibility venv.

## Pre/post-processing reproduced in our own code

Letterbox to a 640 square with grey 114 padding (the source used `auto=True`
minimum-rectangle padding; the ELIS fixture boxes therefore came from a 640×256
input, which is why agreement is judged by IoU); objectness threshold 0.4, then
confidence = objectness × best class score, thresholded again at 0.4;
class-agnostic greedy NMS at IoU 0.4, `max_det` 300; same-class boxes whose
intersection exceeds 40% of either box are unioned (rectangle arithmetic, to a
fixpoint, keeping the lower confidence); boxes rescaled with the letterbox's
actual integer offsets.

## Selecting a model

Set `METASCIENCE_PANEL_DETECTOR_ONNX` to the local ONNX path or pass
`--panel-detector-onnx`. Select `--panel-detector learned` to require the
model. The default `auto` can use gutter splitting without model weights.
Gutter splitting does not supply the chart or blot types used by learned
panel analysis. Check the recorded mode for each run.
