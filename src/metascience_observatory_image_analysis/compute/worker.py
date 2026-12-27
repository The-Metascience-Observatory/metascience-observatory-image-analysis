"""Model execution inside persistent, spawn-created accelerator processes."""

from __future__ import annotations

import os
import time
import json

_stores = {}
_detectors = {}
_own_localization = {}


def own_localization():
    """What THIS worker's localization code is, read once, when the worker
    first imports it: the parts of `text_regions.signature()` that describe
    code rather than the device. The broker that spawned this process may
    have been started by another tree than the client's."""
    if not _own_localization:
        from ..image_forensics import text_regions
        from .devices import workload_signature
        from pathlib import Path
        import hashlib

        _own_localization.update(
            version=text_regions.VERSION, config=text_regions.CONFIG,
            implementation=hashlib.sha256(Path(text_regions.__file__).read_bytes()).hexdigest(),
            workload=workload_signature("craft"))
    return _own_localization


def check_localization_signature(signature):
    """Refuse, by name, to compute masks a client would file under a
    signature that does not describe the code computing them."""
    from .contracts import WorkerCodeMismatch

    own = own_localization()
    theirs = {"version": signature.get("version"), "config": signature.get("config"),
              "implementation": signature.get("implementation"),
              "workload": (signature.get("execution") or {}).get("implementation")}
    differs = sorted(k for k in own if json.dumps(own[k], sort_keys=True)
                     != json.dumps(theirs[k], sort_keys=True))
    if differs:
        raise WorkerCodeMismatch(
            f"worker_code_mismatch: this worker's localization {', '.join(differs)} "
            "differs from the client's signature; no masks were computed")


def memory_snapshot(device):
    import torch
    import psutil

    if device == "cpu":
        return {"pid": os.getpid(), "rss": psutil.Process().memory_info().rss, "device_reserved": 0}
    if device == "mps":
        return {
            "pid": os.getpid(),
            "rss": psutil.Process().memory_info().rss,
            "device_reserved": torch.mps.driver_allocated_memory(),
            "free_bytes": psutil.virtual_memory().available,
            "total_bytes": psutil.virtual_memory().total,
        }
    with torch.cuda.device(device):
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        reusable = max(0, reserved - torch.cuda.memory_allocated())
    # NVML includes ONNX allocations and CUDA contexts that PyTorch cannot see.
    try:
        import pynvml

        pynvml.nvmlInit()
        props = torch.cuda.get_device_properties(device)
        uuid = str(props.uuid)
        handle = pynvml.nvmlDeviceGetHandleByUUID(
            "GPU-" + uuid if not uuid.startswith("GPU-") else uuid
        )
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if process.pid == os.getpid():
                reserved = max(reserved, process.usedGpuMemory)
    except Exception:  # A failed optional monitor must use conservative accounting.
        # Without per-process accounting, do not keep untracked ONNX sessions resident.
        if os.environ.get("METASCIENCE_WORKER_LAST_WORKLOAD") in ("panel", "document"):
            reserved = total - free
    return {
        "pid": os.getpid(),
        "rss": psutil.Process().memory_info().rss,
        "device_reserved": reserved,
        "torch_reusable_bytes": reusable,
        "free_bytes": free,
        "total_bytes": total,
    }


def execute(task):
    import faulthandler

    # Keep a native-worker stall diagnosable without privileged process attach.
    faulthandler.dump_traceback_later(60, repeat=True)
    try:
        return _execute(task)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _execute(task):
    import torch
    from ..image_forensics.within_parallel import _init_limits
    from .contracts import digest

    _init_limits()
    execution = task["execution"]
    device = execution["device"]
    os.environ["METASCIENCE_COMPUTE_WORKER"] = "1"
    os.environ["METASCIENCE_DEVICE"] = device
    os.environ["METASCIENCE_WORKER_EXECUTION"] = json.dumps(execution)
    os.environ["METASCIENCE_INFERENCE_THREADS"] = str(task.get("threads", 4))
    torch.set_num_threads(task.get("threads", 4))
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        if task.get("device_limit_bytes"):
            limit = task["device_limit_bytes"]
            os.environ["METASCIENCE_WORKER_DEVICE_BYTES"] = str(limit)
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
    started = time.monotonic()
    workload = task["workload"]
    os.environ["METASCIENCE_WORKER_LAST_WORKLOAD"] = workload
    if workload == "craft":
        import numpy as np
        from ..image_forensics.text_regions import PreparedImage, TextRegionStore, CraftDetector

        signature = task["signature"]
        check_localization_signature(signature)
        key = digest([signature, task.get("cache_root")])
        if key not in _stores:
            model_key = digest(signature)
            if model_key not in _detectors:
                _detectors.clear()
                _detectors[model_key] = CraftDetector(task.get("threads", 4), device=device)
            _stores.clear()
            _stores[key] = TextRegionStore(
                task.get("cache_root"), detector=_detectors[model_key], engine_signature=signature
            )
        paths = task.get("paths") or [task["path"]]
        images = [
            PreparedImage.from_bgr(np.load(path, mmap_mode="r", allow_pickle=False))
            for path in paths
        ]
        if len(images) > 1:
            from .craft_batch import localize

            outputs = localize(_stores[key], images)
        else:
            outputs = [_stores[key].localize(images[0])]
        if any(record["status"] != "measured" for record, _ in outputs):
            raise RuntimeError("CRAFT batch contains unavailable localization")
        result = (
            {"records": [dict(record=r, timing=t) for r, t in outputs]}
            if task.get("paths")
            else dict(record=outputs[0][0], timing=outputs[0][1])
        )
    elif workload == "panel":
        import numpy as np
        from ..image_forensics.panel_detector import detect_panels

        result = {
            "result": detect_panels(
                np.load(task["path"], mmap_mode="r", allow_pickle=False),
                task["weights"],
                **task.get("options", {}),
            )
        }
        if result["result"].get("unavailable"):
            raise RuntimeError(result["result"].get("reason", "panel detection unavailable"))
    elif workload == "overlap":
        import numpy as np
        from ..image_forensics.overlap_field import peak_on

        with np.load(task["path"], allow_pickle=False) as arrays:
            pair = {k: arrays[k] for k in arrays.files}
        result = {"result": list(peak_on(device, pair["a"], pair["b"],
                                         pair.get("valid_a"), pair.get("valid_b")))}
    elif workload == "document":
        from ..extraction.docling_tables import extract_pdf_tables

        result = {"result": extract_pdf_tables(task["path"], use_cache=False)}
        if result["result"].get("error"):
            raise RuntimeError(result["result"]["error"])
    else:
        raise ValueError(f"Unknown compute workload: {workload}")
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        memory = dict(
            device_allocated=torch.cuda.memory_allocated(),
            device_reserved=torch.cuda.memory_reserved(),
            device_peak_incremental=max(0, torch.cuda.max_memory_allocated() - allocated_before),
            device_peak_allocated=torch.cuda.max_memory_allocated(),
        )
    elif device == "mps":
        torch.mps.synchronize()
        memory = dict(
            device_allocated=torch.mps.current_allocated_memory(),
            device_reserved=torch.mps.driver_allocated_memory(),
        )
    else:
        memory = dict(device_reserved=0)
    result["compute"] = dict(
        execution=execution,
        inference_and_postprocess_seconds=time.monotonic() - started,
        batch_size=len(task.get("paths") or [task.get("path")]),
        **{**memory, **memory_snapshot(device)},
    )
    return result
