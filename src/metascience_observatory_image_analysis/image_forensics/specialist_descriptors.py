"""Type-routed panel fingerprints: one model per image type.

A general copy descriptor cannot tell a copied blot from another blot: real
blots from unrelated papers look alike. MEASURED 2026-11-21 on the pilot
(`scripts/corpus_recall.py`, 5,007 real blot and 6,000 real microscopy
panels): at the cosine that admits half of the planted blot copies, 1,356 real
blot panels have a look-alike in another paper under SSCD and 25 under the
blot model here; for micrographs at the cosine admitting 80% of copies, 998
under SSCD and 49 under the microscopy model. Recall is the same. Each model
is WORSE than SSCD off its own type, so a panel gets the specialist of its
type IN ADDITION to the general descriptor, never instead of it: a mistyped
panel is still found the general way.

The models are Forgeryscope's embedders (V. Kirilenko, github.com/vlad3996/
forgeryscope: timm `nextvit_small`, 1024-d), operator-supplied checkpoint
files, never downloaded or shipped. This module re-implements their loading
and preprocessing with OpenCV so the corpus lane needs neither the package nor
Albumentations; `tests` and a GPU check hold it to the package's own output.
Known limit: both are blind to rotations between quarter turns.

Float32 only. Retrieval only: not fingerprinted, no stamp flag.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

#: name -> checkpoint file, the splitter class it serves, and its preprocessing.
SPECS = {
    "blot": {"file": "wblot_overlap_embedder.ckpt", "panel_class": "Blots",
             "transform": "longest", "width": 320, "height": 64},
    "micro": {"file": "micro_overlap_embedder.ckpt", "panel_class": "Microscopy",
              "transform": "resize", "width": 224, "height": 224},
}


def model_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base).expanduser() / "metascience-observatory" / "models" / "forgeryscope"


def discover(name: str, directory: str | Path | None = None) -> Optional[Path]:
    path = Path(directory).expanduser() / SPECS[name]["file"] if directory else model_dir() / SPECS[name]["file"]
    return path if path.is_file() else None


def prepare(bgr: np.ndarray, spec: dict) -> np.ndarray:
    """One image as the model's uint8 RGB input, [height, width, 3].

    `resize`: squashed to the input size. `longest`: longest side scaled to
    the input width, zero-padded (centred) up to the input size, then squashed
    to it -- so a tall panel is flattened, as the model was trained.
    """
    import cv2
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    width, height = spec["width"], spec["height"]
    if spec["transform"] == "longest":
        h, w = rgb.shape[:2]
        scale = width / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_LINEAR)
        h, w = rgb.shape[:2]
        top, left = max(0, (height - h) // 2), max(0, (width - w) // 2)
        rgb = cv2.copyMakeBorder(rgb, top, max(0, height - h - top), left, max(0, width - w - left),
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)


class Specialist:
    """One loaded embedder. `specialist(images) -> [n, d] float16 unit rows`;
    an absent or empty image is a zero row. Calls are serialised."""

    def __init__(self, name: str, path: str | Path, device: str = "cuda", batch: int = 64):
        import timm
        import torch
        self.name, self.spec, self.path = name, SPECS[name], Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.device, self.batch, self._torch = device, batch, torch
        checkpoint = torch.load(str(self.path), map_location="cpu", weights_only=True)
        hparams, state = checkpoint["hyper_parameters"], checkpoint["state_dict"]
        self.model_name = hparams["model_name"]
        attention = hparams.get("pooling_type", "avg") == "attention"
        self.backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0,
                                          global_pool="" if attention else "avg")
        self.backbone.load_state_dict({k[len("backbone."):]: v for k, v in state.items()
                                       if k.startswith("backbone.")})
        self.backbone.to(device).eval().float()
        self.pool = None
        if attention:
            dim = self.backbone.num_features
            self.pool = torch.nn.Sequential(torch.nn.Conv2d(dim, dim // 4, 1), torch.nn.ReLU(),
                                            torch.nn.Conv2d(dim // 4, 1, 1), torch.nn.Sigmoid())
            self.pool.load_state_dict({k[len("custom_pool.attention."):]: v for k, v in state.items()
                                       if k.startswith("custom_pool.attention.")})
            self.pool.to(device).eval().float()
        config = timm.data.resolve_model_data_config(self.backbone)
        self._mean = torch.tensor(config["mean"], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(config["std"], device=device).view(1, 3, 1, 1)
        self._lock = threading.Lock()

    def identity(self) -> dict:
        return {"name": self.name, "model": self.path.name, "sha256": self.sha256,
                "backbone": self.model_name, "panel_class": self.spec["panel_class"],
                "input": [self.spec["height"], self.spec["width"]], "precision": "float32"}

    def __call__(self, images: Iterable[Optional[np.ndarray]]) -> np.ndarray:
        torch = self._torch
        images = list(images)
        out = []
        for start in range(0, len(images), self.batch):
            part = images[start:start + self.batch]
            ok = np.asarray([im is not None and im.size > 0 for im in part])
            stack = np.zeros((len(part), self.spec["height"], self.spec["width"], 3), np.uint8)
            for i, im in enumerate(part):
                if ok[i]:
                    stack[i] = prepare(im, self.spec)
            with self._lock, torch.no_grad():
                x = torch.from_numpy(stack).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                x = (x - self._mean) / self._std
                if self.pool is None:
                    e = self.backbone(x)
                else:
                    features = self.backbone.forward_features(x)
                    attn = self.pool(features)
                    attn = attn / (attn.sum(dim=(-2, -1), keepdim=True) + 1e-8)
                    e = (features * attn).sum(dim=(-2, -1))
                e = e.flatten(1).float()
                e = (e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
            if not np.isfinite(e).all():
                raise RuntimeError(f"{self.name}: non-finite descriptor values")
            e[~ok] = 0
            out.append(e.astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, 0), np.float16)
