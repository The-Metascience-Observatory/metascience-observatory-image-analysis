"""Bounded device probes in disposable processes; CPU mode never imports torch."""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .contracts import Execution, BackendUnavailable, digest


def cache_root():
    if os.environ.get("METASCIENCE_COMPUTE_CACHE"):
        return Path(os.environ["METASCIENCE_COMPUTE_CACHE"])
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "metascience/compute"


def requested(workload=None):
    global_mode = os.environ.get("METASCIENCE_DEVICE", "auto").strip().lower()
    override = (
        os.environ.get("METASCIENCE_" + str(workload).upper() + "_DEVICE") if workload else None
    )
    mode = (override or global_mode).strip().lower()
    if global_mode == "cpu" and override and mode != "cpu":
        raise ValueError("Global CPU mode conflicts with the workload device override")
    if mode not in ("cpu", "auto", "cuda", "mps") and not (
        mode.startswith("cuda:") and mode[5:].isdigit()
    ):
        raise ValueError("device must be auto, cpu, cuda:N or mps")
    return "cuda:0" if mode == "cuda" else mode


def gpu_python():
    configured = os.environ.get("METASCIENCE_GPU_PYTHON")
    if configured:
        return configured
    installed = (
        cache_root()
        / "nvidia-runtime"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    return str(installed) if installed.is_file() else sys.executable


def versions():
    result = {"python": platform.python_version()}
    for name in (
        "torch",
        "torchvision",
        "easyocr",
        "onnxruntime",
        "onnxruntime-gpu",
        "docling",
        "docling-core",
        "docling-ibm-models",
        "rapidocr",
        "transformers",
        "numpy",
        "opencv-python",
        "opencv-python-headless",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _probe():
    """Executed only in a child. A successful device must perform real arithmetic."""
    result = {"runtime": versions(), "devices": [], "errors": []}
    try:
        import torch

        result["runtime"].update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                try:
                    device = f"cuda:{index}"
                    with torch.cuda.device(index):
                        x = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
                        assert (x @ x.T).cpu()[0, 0].item() == 14
                        torch.cuda.synchronize()
                        free, total = torch.cuda.mem_get_info(index)
                        props = torch.cuda.get_device_properties(index)
                        result["devices"].append(
                            dict(
                                device=device,
                                name=props.name,
                                uuid=str(getattr(props, "uuid", "")),
                                architecture=list(torch.cuda.get_device_capability(index)),
                                total_bytes=total,
                                free_bytes=free,
                            )
                        )
                except Exception as exc:
                    result["errors"].append(f"cuda:{index}: {type(exc).__name__}: {exc}")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            x = torch.ones((4, 4), device="mps")
            assert (x @ x).cpu()[0, 0].item() == 4
            import psutil

            result["devices"].append(
                dict(
                    device="mps",
                    name="Apple MPS",
                    uuid=platform.node(),
                    architecture=platform.machine(),
                    total_bytes=psutil.virtual_memory().total,
                    free_bytes=psutil.virtual_memory().available,
                    unified_memory=True,
                )
            )
    except Exception as exc:
        result["errors"].append(f"PyTorch: {type(exc).__name__}: {exc}")
    try:
        import onnxruntime as ort

        result["runtime"].update(
            ort=ort.__version__,
            ort_providers=ort.get_available_providers(),
            ort_module=str(Path(ort.__file__).resolve()),
        )
    except ImportError:
        result["runtime"]["ort_providers"] = []
    try:
        import pynvml

        pynvml.nvmlInit()
        result["runtime"]["driver"] = pynvml.nvmlSystemGetDriverVersion()
    except Exception:
        result["runtime"]["driver"] = None
    return result


#: One probe, then one retry with a longer deadline. On a loaded machine
#: (several papers importing torch at once) a 30 s probe can time out on a
#: healthy GPU.
PROBE_TIMEOUTS_S = (30, 120)
#: A probe that timed out twice is retried after this long rather than
#: cached for the life of the process: it describes the machine's load at
#: one moment, not its hardware.
PROBE_TIMEOUT_RETRY_S = 600
PROBE_TIMEOUT = "device_probe_timeout"
_probes = {}
_probe_timeouts = {}


def _discover(executable, visible):
    """The probe report for one runtime and device namespace.

    A completed probe (devices found, or a definite failure) is cached per
    process. A TIMEOUT is not a completed probe: it used to be cached exactly
    like "no devices", so one slow probe silently flipped a whole run to CPU
    under the reason `no_qualified_accelerator`. It is now retried once with a
    longer deadline, and if that also times out the report carries
    `probe_state: "timeout"`, which `resolve` names."""
    key = (executable, visible)
    if key in _probes:
        return _probes[key]
    stamp, report = _probe_timeouts.get(key, (None, None))
    if stamp is not None and time.monotonic() - stamp < PROBE_TIMEOUT_RETRY_S:
        return report
    for timeout in PROBE_TIMEOUTS_S:
        try:
            proc = subprocess.run(
                [executable, "-m", __name__, "--probe"],
                capture_output=True, text=True, timeout=timeout,
            )
            if proc.returncode:
                raise BackendUnavailable(proc.stderr[-1500:])
            report = json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            continue
        except (OSError, ValueError, BackendUnavailable) as exc:
            report = {"runtime": {}, "devices": [], "errors": [f"device_probe_failed: {exc}"]}
        _probes[key] = report
        _probe_timeouts.pop(key, None)
        return report
    report = {"runtime": {}, "devices": [], "probe_state": "timeout",
              "errors": [f"{PROBE_TIMEOUT}: no answer within "
                         f"{' then '.join(f'{t}s' for t in PROBE_TIMEOUTS_S)}"]}
    _probe_timeouts[key] = (time.monotonic(), report)
    return report


def _clear_probe_cache():
    _probes.clear()
    _probe_timeouts.clear()


_discover.cache_clear = _clear_probe_cache


def discover():
    return _discover(gpu_python(), os.environ.get("CUDA_VISIBLE_DEVICES"))


def workload_signature(workload):
    root = Path(__file__).resolve().parents[1]
    names = {
        "craft": ["image_forensics/text_regions.py", "compute/craft_batch.py"],
        "panel": ["image_forensics/panel_detector.py"],
        "document": ["extraction/docling_tables.py", "compute/document.py"],
        "match": ["compute/match.py"],
        "overlap": ["compute/overlap.py", "image_forensics/overlap_field.py"],
        # The blot pass's strip alignment search; strips.py holds the rules
        # it reproduces, so editing them re-requires the comparison.
        "blot_ncc": ["compute/blot_ncc.py", "image_forensics/blots/strips.py"],
    }.get(workload, [])
    import hashlib

    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in [*names, "compute/worker.py", "compute/devices.py"]
    }


@functools.lru_cache(maxsize=2048)
def _file_hash(path, size, mtime):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_identity(workload, model=None):
    if workload == "craft":
        from ..image_forensics.text_regions import model_path, CONFIG

        path, config = model_path(), CONFIG
    elif workload == "match":
        # A model-free exact kernel: its identity is its algorithm.
        from .match import ALGORITHM

        return {"sha256": None, "config": ALGORITHM}
    elif workload == "overlap":
        from .overlap import ALGORITHM

        return {"sha256": None, "config": ALGORITHM}
    elif workload == "blot_ncc":
        from .blot_ncc import ALGORITHM

        return {"sha256": None, "config": ALGORITHM}
    elif workload == "panel":
        from ..image_forensics.model_store import discover_panel_detector_onnx

        path, _ = discover_panel_detector_onnx(model)
        config = {"precision": "float32", "use_tf32": False}
    else:
        from .document import model_manifest

        return model_manifest()
    return {
        "sha256": _file_hash(str(path), path.stat().st_size, path.stat().st_mtime_ns)
        if path and path.is_file()
        else None,
        "config": config,
    }


def qualification_key(workload, runtime, device, model=None):
    numerical_device = {k: v for k, v in device.items() if k not in ("free_bytes", "total_bytes")}
    return digest(
        [
            workload,
            runtime,
            numerical_device,
            workload_signature(workload),
            model_identity(workload, model),
        ]
    )


def resolve(workload, model=None):
    if os.environ.get("METASCIENCE_COMPUTE_WORKER") == "1":
        assigned = json.loads(os.environ.get("METASCIENCE_WORKER_EXECUTION", "{}"))
        if assigned.get("workload") == workload:
            return Execution(**assigned)
    mode = requested(workload)
    if mode == "cpu":
        return Execution(mode, "cpu", workload, "cpu_requested", versions(), True)
    report = discover()
    candidates = [d for d in report["devices"] if mode == "auto" or d["device"] == mode]
    for device in candidates:
        if workload == "panel" and (
            device["device"] == "mps"
            or "CUDAExecutionProvider" not in report["runtime"].get("ort_providers", [])
        ):
            continue
        key = qualification_key(workload, report["runtime"], device, model)
        path = cache_root() / "qualification" / f"{key}.json"
        qualified = False
        try:
            saved = json.loads(path.read_text())
            qualified = saved.get("key") == key and saved.get("passed") is True
        except (OSError, ValueError):
            pass
        runtime = {
            **report["runtime"],
            "hardware": {k: v for k, v in device.items() if k not in ("free_bytes", "total_bytes")},
        }
        if qualified or mode != "auto":
            return Execution(
                mode,
                device["device"],
                workload,
                "qualified_accelerator" if qualified else "explicit_unqualified_backend",
                runtime,
                qualified,
            )
    if mode != "auto":
        raise BackendUnavailable(
            f"{workload}: requested {mode} unavailable: {report['errors'] or 'provider unsupported'}"
        )
    if report.get("probe_state") == "timeout":
        # CPU because we could not LOOK, not because no accelerator qualified:
        # named, and not recorded as the qualified choice.
        return Execution(mode, "cpu", workload, PROBE_TIMEOUT, versions(), False)
    return Execution(mode, "cpu", workload, "no_qualified_accelerator", versions(), True)


if __name__ == "__main__":
    print(json.dumps(_probe(), allow_nan=False))
