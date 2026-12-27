"""Explicit encoder comparison for a clip's exact dimensions/rate/frame count."""

import json
import math
from pathlib import Path
import statistics
import tempfile

from ..atomicio import atomic_write_text
from .devices import cache_root
from .profiles import device_mode
from .video import encode, profile_key, validate


def compare(source, output, device="cuda:0", save=False):
    import cv2
    import numpy as np

    key, (width, height, frames), fps = profile_key(source)
    trials = []
    with tempfile.TemporaryDirectory(prefix="video-calibration-") as directory:
        for repeat in range(2):
            for selected in ("cpu", device) if repeat == 0 else (device, "cpu"):
                target = Path(directory) / f"{repeat}-{selected.replace(':', '-')}.mp4"
                with device_mode(selected):
                    record = encode(
                        source,
                        target,
                        fps=fps,
                        validator=lambda p: validate(p, (width, height), frames, fps),
                    )
                original, encoded = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(target))
                quality = []
                try:
                    for index in sorted({0, frames // 4, frames // 2, 3 * frames // 4, frames - 1}):
                        original.set(cv2.CAP_PROP_POS_FRAMES, index)
                        encoded.set(cv2.CAP_PROP_POS_FRAMES, index)
                        ok_a, a = original.read()
                        ok_b, b = encoded.read()
                        if not ok_a or not ok_b:
                            raise RuntimeError("Video quality sample unreadable")
                        mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
                        quality.append(100.0 if mse == 0 else 10 * math.log10(255**2 / mse))
                finally:
                    original.release()
                    encoded.release()
                trials.append(
                    dict(
                        device=selected,
                        round=repeat,
                        encoding=record,
                        seconds=sum(a["seconds"] for a in record["attempts"]),
                        sampled_psnr_db=quality,
                    )
                )
    medians = {
        d: statistics.median(t["seconds"] for t in trials if t["device"] == d)
        for d in ("cpu", device)
    }
    # This is encoding fidelity, not an image-forensics acceptance gate.
    passed = all(min(t["sampled_psnr_db"]) >= 35 for t in trials)
    faster = medians["cpu"] / medians[device] > 1.05
    selected = (
        next(t["encoding"]["encoder"] for t in trials if t["device"] == device)
        if faster
        else "libx264"
    )
    result = dict(
        key=key,
        source=str(Path(source).resolve()),
        passed=passed,
        selected=selected if passed else "libx264",
        shape=[width, height],
        frames=frames,
        fps=fps,
        median_seconds=medians,
        speedup=medians["cpu"] / medians[device],
        quality_policy="five decoded samples, every PSNR >=35 dB; validated size/rate/count/endpoint seeks",
        trials=trials,
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(output), json.dumps(result, indent=2))
    if save and passed:
        target = cache_root() / "video-profiles" / f"{key}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, json.dumps(result))
    return result
