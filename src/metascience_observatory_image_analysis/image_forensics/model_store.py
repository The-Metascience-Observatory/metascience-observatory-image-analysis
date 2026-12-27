"""Where an operator-supplied model lives, and how `auto` finds it.

THE FAILURE THIS EXISTS TO FIX. `panel_detector.resolve_weights_path` consults
`METASCIENCE_PANEL_DETECTOR_ONNX` or an explicit `--panel-detector-onnx`, and
nothing else. `panels.resolve_panel_detector` therefore resolved `auto` to
`gutter` on a machine where **both exported models were sitting installed** in
the directory `docs/panel_detector_weights.md` tells the operator to put them
in. No panel got a `panel_type`, so the low-texture routing gate (v1.55.0) and
the `chart_template` pair demotion (v1.57.0) were both structurally inert.

MEASURED on the embargoed 2026-09 corpus: `panel_type` null for every panel of 2,582
papers, the sweep stamp reading `panel_detector: "gutter"`,
`panel_detector_weights_sha256: ""` -- and ~90% of the 2,031 candidates Dan
then reviewed by hand were charts, the exact class those two gates exist to
remove. The gates were not wrong. They were never asked.

DISCOVERY IS NOT A STAMP. This module deliberately sits outside
`retain.FINGERPRINT_FILES`: it decides only WHERE a model file is found, never
what the detector does with it. The resolved mode and the weights sha256 are
the stamp flags, and two runs with the same flags give the same answers however
the path was located. Callers pass the discovered path as the *explicit*
`panel_detector_onnx`, so `panel_detector`'s own resolution and hashing are
untouched.

AN AMBIGUOUS DIRECTORY REFUSES. Two `.onnx` files and no canonical name is not
a coin flip -- picking one silently would stamp runs with a model nobody chose,
and the 4-class and 5-class exports are different classifiers (the 4-class one
has no `Body Imaging`, the class both known misclassifications landed in). The
operator names the choice, by symlinking or copying it to `panel_detector.onnx`.
"""
from __future__ import annotations

import os
from pathlib import Path

#: The canonical filename inside `MODEL_DIR`. A directory holding several
#: exports is resolved by this name alone.
CANONICAL = "panel_detector.onnx"


def model_dir() -> Path:
    """The documented install directory, honouring `XDG_DATA_HOME`."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "panel_detector"


def discover_panel_detector_onnx(explicit: str | Path | None = None) -> tuple[Path | None, str]:
    """`(path, note)` for the model to use, without deciding anything else.

    Preference: an explicit path or `METASCIENCE_PANEL_DETECTOR_ONNX` (the
    caller has already chosen) > `MODEL_DIR/panel_detector.onnx` > the single
    `.onnx` in `MODEL_DIR` > nothing, with a note naming why.

    `note` is always non-empty when the answer is not an explicit path: it is
    written into `sweep.json` so "why did this run use gutters" is answerable
    from the run months later, instead of from a log line nobody kept.
    """
    from .panel_detector import ENV_VAR

    if explicit:
        return Path(str(explicit)).expanduser(), ""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return Path(env).expanduser(), f"{ENV_VAR} names {env}"
    directory = model_dir()
    canonical = directory / CANONICAL
    if canonical.is_file():
        return canonical, f"discovered {canonical}"
    if not directory.is_dir():
        return None, (f"no model: {ENV_VAR} is unset and {directory} does not exist "
                      "(see docs/panel_detector_weights.md for the export recipe)")
    found = sorted(p for p in directory.glob("*.onnx") if p.is_file())
    if not found:
        return None, (f"no model: {ENV_VAR} is unset and {directory} holds no .onnx "
                      "(see docs/panel_detector_weights.md for the export recipe)")
    if len(found) == 1:
        return found[0], f"discovered {found[0]}"
    names = ", ".join(p.name for p in found)
    return None, (
        f"REFUSING TO CHOOSE: {directory} holds {len(found)} models ({names}) and no "
        f"{CANONICAL}. They are different classifiers, so picking one would stamp "
        f"runs with a model nobody selected. Name the one you want by copying or "
        f"symlinking it to {CANONICAL}, or set {ENV_VAR}.")


def panel_detector_resolution(requested: str, explicit: str | Path | None = None) -> dict:
    """What a run should record about how its panel detector was chosen.

    Returns the discovered path and the note beside the REQUESTED mode. The
    resolved mode stays `panels.resolve_panel_detector`'s decision -- this only
    supplies the path it gets to judge, and the audit trail for the choice.
    """
    path, note = discover_panel_detector_onnx(explicit)
    return {"requested": requested, "explicit": str(explicit) if explicit else None,
            "weights_path": str(path) if path else None, "note": note}
