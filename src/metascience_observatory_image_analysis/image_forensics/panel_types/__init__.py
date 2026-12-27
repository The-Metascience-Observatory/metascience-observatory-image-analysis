"""The panel-type classifier: a shadow sidecar and one detector consumer.

A separate model from the splitter (`panel_detector.py`): the splitter's class
is a by-product of a box, so a panel with no box has no type, and on our own
corpora its `Flow Cytometry` and `Body Imaging` classes were measured about
half wrong (2026-11-19, `ground_truth/panel_types`). The model is an
operator-supplied ONNX file, never downloaded or shipped.

`model.py` finds and runs the model. `scan.py` scores EVERY panel of a swept
paper into `panels/types/panel_types.json`: packaging, outside the detector
fingerprint, read by no detector. `gate.py` is the typed-chart demotion
(2026-11-24), which IS a detector answer: it and `model.py` are in
`retain.FINGERPRINT_FILES`, and `panel_classifier` /
`panel_classifier_weights_sha256` are stamp flags. `panel_type` (the splitter's
class) is unchanged. Read `docs/panel_types.md` before adding a consumer.
"""
