"""Find, describe and run the operator-supplied panel-type classifier.

The model is ONE ONNX file that takes a letterboxed RGB panel in [0, 1] and
returns a sigmoid score per class. Everything that defines its answer is read
FROM THE FILE: the class names, the input size and the pad colour are metadata
written by `scripts/panel_types/export_onnx.py`. A file without them is
refused, never guessed at. The model is never downloaded and never shipped.

Discovery follows `model_store.py`: an explicit path, then
`METASCIENCE_PANEL_CLASSIFIER_ONNX`, then `panel_classifier.onnx` in the
install directory, then a lone `.onnx` there; several files and no canonical
name REFUSES BY NAME rather than choosing.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ENV_VAR = "METASCIENCE_PANEL_CLASSIFIER_ONNX"
CANONICAL = "panel_classifier.onnx"


class ModelUnavailable(RuntimeError):
    """No usable classifier. Never read as "the panels have no type"."""


def model_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "panel_classifier"


def discover(explicit: str | Path | None = None) -> tuple[Optional[Path], str]:
    """`(path, note)`; `path` is None with a note saying why."""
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
        return None, f"no model: {ENV_VAR} is unset and {directory} does not exist (see docs/panel_types.md)"
    found = sorted(p for p in directory.glob("*.onnx") if p.is_file())
    if not found:
        return None, f"no model: {ENV_VAR} is unset and {directory} holds no .onnx (see docs/panel_types.md)"
    if len(found) == 1:
        return found[0], f"discovered {found[0]}"
    names = ", ".join(p.name for p in found)
    return None, (f"REFUSING TO CHOOSE: {directory} holds {len(found)} models ({names}) and no "
                  f"{CANONICAL}. Name the one you want by copying or symlinking it to "
                  f"{CANONICAL}, or set {ENV_VAR}.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def letterbox(image, size: int, pad: tuple[int, int, int]) -> np.ndarray:
    """The panel shrunk to fit a `size` square (PIL thumbnail, BICUBIC),
    centred on a `pad`-coloured canvas; float32 CHW in [0, 1]. This is the
    preprocessing the probe was trained with: changing it changes answers."""
    from PIL import Image
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), pad)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0


@dataclass
class Classifier:
    path: Path
    sha256: str
    classes: tuple[str, ...]
    input_size: int
    pad: tuple[int, int, int]
    metadata: dict
    provider: str
    session: object

    def identity(self) -> dict:
        """What a sidecar stamp records about the model and how it ran."""
        return {"sha256": self.sha256, "classes": list(self.classes), "input_size": self.input_size,
                "pad_color": list(self.pad), "backbone": self.metadata.get("backbone"),
                "probe_sha256": self.metadata.get("probe_sha256"), "provider": self.provider}

    def scores(self, images: list) -> np.ndarray:
        """One row of class scores per PIL image."""
        batch = np.stack([letterbox(image, self.input_size, self.pad) for image in images])
        return self.session.run(None, {self.session.get_inputs()[0].name: batch})[0]


def _providers(device: str) -> list[str]:
    import onnxruntime
    available = onnxruntime.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        _load_cuda_libraries()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        raise ModelUnavailable(
            "--device cuda: this interpreter's onnxruntime has no CUDAExecutionProvider "
            f"(it offers {', '.join(available)}); run the verb with the GPU runtime's python")
    return ["CPUExecutionProvider"]


def _load_cuda_libraries() -> None:
    """Make cuDNN and cuBLAS loadable before the session is built. The GPU
    runtime (docs/gpu-execution.md) installs onnxruntime-gpu WITHOUT its
    NVIDIA wheels and borrows the ones the system torch ships; importing torch
    is what loads them, as the compute worker does. Without this the session
    silently selects the CPU provider (measured 2026-11-19: 1.3 s per panel)."""
    import importlib

    import onnxruntime
    try:
        importlib.import_module("torch")
    except ImportError:
        pass
    if hasattr(onnxruntime, "preload_dlls"):
        try:
            onnxruntime.preload_dlls()
        except Exception:  # the session below reports what it actually got
            pass


def load(explicit: str | Path | None = None, device: str = "auto") -> Classifier:
    """The classifier, or `ModelUnavailable` naming why there is none."""
    path, note = discover(explicit)
    if path is None:
        raise ModelUnavailable(note)
    if not path.is_file():
        raise ModelUnavailable(f"no model: {path} is not a file")
    try:
        import onnxruntime
    except ImportError as exc:
        raise ModelUnavailable("onnxruntime is not installed in this interpreter") from exc
    try:
        session = onnxruntime.InferenceSession(str(path), providers=_providers(device))
    except ModelUnavailable:
        raise
    except Exception as exc:
        raise ModelUnavailable(f"{path} could not be loaded: {exc}") from exc
    if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise ModelUnavailable(
            "--device cuda: the session fell back to "
            f"{session.get_providers()[0]} (CUDA libraries not loadable in this interpreter)")
    metadata = dict(session.get_modelmeta().custom_metadata_map)
    try:
        classes = tuple(json.loads(metadata["classes"]))
        size = int(metadata["input_size"])
        pad = tuple(int(x) for x in metadata["pad_color"].split(","))
    except (KeyError, ValueError) as exc:
        raise ModelUnavailable(
            f"{path} does not describe itself (classes, input_size, pad_color): re-export it "
            "with scripts/panel_types/export_onnx.py") from exc
    if not classes or len(pad) != 3:
        raise ModelUnavailable(f"{path}: empty class list or malformed pad_color")
    return Classifier(path=path, sha256=sha256_file(path), classes=classes, input_size=size, pad=pad,
                      metadata=metadata, provider=session.get_providers()[0], session=session)
