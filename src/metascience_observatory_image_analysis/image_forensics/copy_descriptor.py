"""Whole-panel copy-detection descriptor for the corpus re-use screen.

One unit vector per panel from an operator-supplied TorchScript model (SSCD,
Pizzi et al. 2022; never downloaded or shipped by this package). It NOMINATES
panel pairs for the unchanged pair matcher and decides nothing.

Why it exists, MEASURED 2026-11-21 on 9,600 planted copies among 99,151 pilot
panels (`scripts/corpus_recall.py`): keypoint voting alone nominates 79% (blots
58%); with this descriptor's ten nearest neighbours 89% (blots 75%). It reads
pixels, so it does not fail where a panel has too few keypoints. It is NOT
rotation invariant: a query is also asked mirrored and at quarter turns, and
in-between angles are left to the keypoint search.

Precision is not a choice here. In half precision (cast or autocast) the model
returns ONE constant vector for every image, with no NaN to give it away:
every pair scores cosine 1.0. The model runs in float32 and that is recorded.

Retrieval only: not fingerprinted, no stamp flag.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ENV_VAR = "METASCIENCE_COPY_DESCRIPTOR"
CANONICAL = "copy_descriptor.torchscript.pt"
SIDE = 288
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VIEWS = ("normal", "flip", "rot90", "rot180", "rot270")
PRECISION = "float32"


def model_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "copy_detector"


def discover(explicit: str | Path | None = None) -> tuple[Optional[Path], str]:
    """(path, note), as `model_store` does for the panel detector: an explicit
    path or the env var, then the canonical name, then a lone model; several
    models and no canonical name is refused by name, never chosen."""
    if explicit:
        return Path(str(explicit)).expanduser(), ""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return Path(env).expanduser(), f"{ENV_VAR} names {env}"
    directory = model_dir()
    if (directory / CANONICAL).is_file():
        return directory / CANONICAL, f"discovered {directory / CANONICAL}"
    found = sorted(directory.glob("*.torchscript.pt")) if directory.is_dir() else []
    if len(found) == 1:
        return found[0], f"discovered {found[0]}"
    if not found:
        return None, f"no model: {ENV_VAR} is unset and {directory} holds no .torchscript.pt"
    return None, (f"REFUSING TO CHOOSE: {directory} holds {len(found)} models "
                  f"({', '.join(p.name for p in found)}) and no {CANONICAL}")


def view(bgr: np.ndarray, name: str) -> np.ndarray:
    """One of `VIEWS` of an image: what a mirrored or quarter-turned copy shows."""
    if name == "normal":
        return bgr
    if name == "flip":
        return bgr[:, ::-1]
    k = {"rot90": -1, "rot180": 2, "rot270": 1}[name]      # rot90 is clockwise
    return np.rot90(bgr, k)


class Descriptor:
    """The loaded model. Calls are serialised: one batch on the device at a time."""

    def __init__(self, path: str | Path, device: str = "cuda", batch: int = 64):
        import torch
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.device, self.batch = device, batch
        self._torch = torch
        self._model = torch.jit.load(str(self.path), map_location=device).eval()
        self._mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self._lock = threading.Lock()

    def identity(self) -> dict:
        return {"model": self.path.name, "sha256": self.sha256, "side": SIDE, "precision": PRECISION}

    def __call__(self, images: Iterable[Optional[np.ndarray]]) -> np.ndarray:
        """[n, d] float16 unit rows; an absent or empty image is a ZERO row,
        which no query can retrieve."""
        import cv2
        torch = self._torch
        images = list(images)
        out = []
        for start in range(0, len(images), self.batch):
            part = images[start:start + self.batch]
            ok = np.asarray([im is not None and im.size > 0 for im in part])
            stack = np.zeros((len(part), SIDE, SIDE, 3), np.uint8)
            for i, im in enumerate(part):
                if ok[i]:
                    stack[i] = cv2.resize(np.ascontiguousarray(im), (SIDE, SIDE),
                                          interpolation=cv2.INTER_AREA)[:, :, ::-1]
            with self._lock, torch.no_grad():
                x = torch.from_numpy(stack).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                e = self._model((x - self._mean) / self._std).float()
                e = (e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
            e[~ok] = 0
            out.append(e.astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, 0), np.float16)


PROBE_NAME = "nonphoto_probe.npz"


class NonPhotoProbe:
    """"Is this panel a chart, diagram or table?", read off the copy descriptor.

    A logistic probe taught by the panel-type classifier
    (`scripts/train_nonphoto_probe.py`). It exists for UNTYPED panels -- whole
    figures in which the splitter found nothing -- which in the 2026-11-21
    pilot were 22% of panels and both sides of 73% of the pairs the keypoint
    search nominated. MEASURED there, threshold 0.99, 5-fold held out: 13,902
    of 16,951 non-photographs flagged, 4 of 2,859 photographs; read by eye, 64
    of 64 sampled flagged panels were charts, tables, diagrams or text.

    The probe belongs to ONE descriptor model: it refuses any other.
    """

    def __init__(self, path: str | Path, descriptor_sha256: str):
        import json
        z = np.load(Path(path))
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("descriptor_sha256") != descriptor_sha256:
            raise ValueError(f"{path} was trained on another copy descriptor "
                             f"({str(self.meta.get('descriptor_sha256'))[:12]}, not {descriptor_sha256[:12]})")
        self.coef = z["coef"].astype(np.float32)
        self.intercept = float(z["intercept"][0])
        self.threshold = float(self.meta["threshold"])
        self.path = Path(path)

    def identity(self) -> dict:
        return {"probe": self.path.name, "threshold": self.threshold,
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}

    def scores(self, descriptors: np.ndarray) -> np.ndarray:
        """Probability of "not a photograph" per row; a zero row scores 0."""
        x = np.asarray(descriptors, np.float32)
        out = 1.0 / (1.0 + np.exp(-(x @ self.coef + self.intercept)))
        out[~x.any(axis=1)] = 0.0
        return out.astype(np.float32)


def discover_probe(model_path: Path, explicit: str | Path | None = None) -> Optional[Path]:
    """The probe beside the descriptor model, or an explicit path; else None."""
    if explicit:
        return Path(str(explicit)).expanduser()
    beside = Path(model_path).parent / PROBE_NAME
    return beside if beside.is_file() else None
