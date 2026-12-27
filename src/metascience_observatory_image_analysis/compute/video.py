"""Bounded hardware H.264 encoding with an explicit software fallback record."""

import shutil
import subprocess
import sys
import time
import json

from ..atomicio import file_lock
from .devices import cache_root, requested


def profile_key(source):
    """Exact clip geometry and frame count; never extrapolate encoder speed."""
    import cv2
    from pathlib import Path
    from .contracts import digest
    from .devices import discover

    cap = cv2.VideoCapture(str(source))
    try:
        shape = [
            int(cap.get(key))
            for key in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FRAME_COUNT,
            )
        ]
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if min(shape) <= 0 or fps <= 0:
        raise ValueError("Cannot qualify unreadable video")
    binary = Path(shutil.which("ffmpeg"))
    report = discover()
    hardware = [
        {k: row.get(k) for k in ("uuid", "architecture", "name", "device")}
        for row in report["devices"]
    ]
    key = digest(
        [
            shape,
            fps,
            str(binary),
            binary.stat().st_mtime_ns,
            report["runtime"].get("driver"),
            hardware,
            Path(__file__).read_text(),
        ]
    )
    return key, shape, fps


def automatic_encoders(source, hardware):
    try:
        key, _, _ = profile_key(source)
        saved = json.loads((cache_root() / "video-profiles" / f"{key}.json").read_text())
        if saved.get("passed") is True and saved.get("selected") == hardware:
            return [hardware, "libx264"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return ["libx264"]


def validate(path, size, frames, fps):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rate = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
        valid = ok and frame.shape[1::-1] == size and count == frames and abs(rate - fps) < 0.001
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, count - 1))
        if not valid or not cap.read()[0]:
            raise RuntimeError("encoded video failed frame-count/size/rate/endpoint validation")
    finally:
        cap.release()


def encode(source, destination, *, fps, validator=None):
    mode = requested("video")
    if (
        mode == "mps"
        and sys.platform != "darwin"
        or mode.startswith("cuda:")
        and sys.platform == "darwin"
    ):
        raise RuntimeError(f"Video backend {mode} is unsupported on {sys.platform}")
    if not shutil.which("ffmpeg"):
        if mode not in ("auto", "cpu"):
            raise RuntimeError("Requested hardware video encoding requires ffmpeg")
        shutil.copyfile(source, destination)
        if validator:
            validator(destination)
        return dict(encoder="opencv_mp4v", fallback_reason="ffmpeg_unavailable", attempts=[])
    hardware = "h264_videotoolbox" if sys.platform == "darwin" else "h264_nvenc"
    encoders = ["libx264"] if mode == "cpu" else [hardware]
    if mode == "auto":
        encoders = automatic_encoders(source, hardware)
    attempts = []
    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    for encoder in encoders:
        args = [
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-c:v",
            encoder,
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(max(1, round(fps * 2))),
            "-movflags",
            "+faststart",
        ]
        if encoder == "libx264":
            args += ["-crf", "20"]
        elif encoder == "h264_nvenc":
            # NVENC B frames in this FFmpeg/OpenCV combination fail seeking to
            # the final frame. Closed, B-frame-free GOPs passed the seek check.
            args += [
                "-preset",
                "p6",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                "19",
                "-b:v",
                "0",
                "-bf",
                "0",
            ]
            if mode.startswith("cuda:"):
                args += ["-gpu", mode.split(":")[1]]
        else:
            args += ["-q:v", "75", "-allow_sw", "0"]
        started = time.monotonic()
        # Encoder engines have an independent one-job admission lane. Avoid
        # occupying inference threads while waiting for the fixed-function unit.
        with file_lock(root / (encoder + ".lock")):
            from ..image_forensics.image_resources import stage_slots

            try:
                with stage_slots(2, 256 * 1024**2) as threads:
                    args[args.index("-threads") + 1] = str(threads)
                    result = subprocess.run(
                        [*args, str(destination)], capture_output=True, timeout=300
                    )
                reason = (
                    result.stderr.decode(errors="replace")[-1500:] if result.returncode else None
                )
                if reason is None and validator:
                    validator(destination)
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
        attempts.append(dict(encoder=encoder, seconds=time.monotonic() - started, error=reason))
        if reason is None:
            return dict(
                encoder=encoder,
                requested=mode,
                selection_reason=(
                    "qualified_performance_profile"
                    if mode == "auto" and encoders[0] != "libx264"
                    else "cpu_reference"
                    if mode == "auto"
                    else "explicit_device"
                ),
                attempts=attempts,
                fallback_reason=attempts[0]["error"] if len(attempts) > 1 else None,
            )
    raise RuntimeError(f"video encoding failed: {attempts[-1]['error']}")
