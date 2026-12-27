"""Explicit Docling OCR policy and verification of its actual ONNX sessions."""

import os
import contextlib


def model_manifest():
    """Hash local Docling model snapshots and RapidOCR's installed assets."""
    from pathlib import Path
    import importlib.util
    from .devices import _file_hash
    from .contracts import digest

    home = Path.home()
    hub = Path(
        os.environ.get(
            "HF_HUB_CACHE", Path(os.environ.get("HF_HOME", home / ".cache/huggingface")) / "hub"
        )
    )
    roots = list(hub.glob("models--docling*/snapshots"))
    roots.append(Path(os.environ.get("DOCLING_CACHE_DIR", home / ".cache/docling")) / "models")
    spec = importlib.util.find_spec("rapidocr")
    if spec and spec.origin:
        roots.append(Path(spec.origin).parent / "models")
    files = {}
    for index, root in enumerate(sorted(roots)):
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file() and not path.name.endswith((".lock", ".incomplete")):
                    stat = path.stat()
                    files[f"{index}/{path.relative_to(root)}"] = _file_hash(
                        str(path), stat.st_size, stat.st_mtime_ns
                    )
    return dict(sha256=digest(files), files=files, status="available" if files else "unavailable")


@contextlib.contextmanager
def admission():
    from .execution import in_worker

    if in_worker():
        yield
        return
    from ..image_forensics.image_resources import stage_slots
    from .leases import HostLeases
    import psutil
    import torch
    from threadpoolctl import threadpool_limits

    with stage_slots(4, 512 * 1024**2) as threads:
        previous = os.environ.get("METASCIENCE_INFERENCE_THREADS")
        os.environ["METASCIENCE_INFERENCE_THREADS"] = str(threads)
        torch.set_num_threads(threads)
        try:
            with threadpool_limits(limits=threads):
                yield
        finally:
            if previous is None:
                os.environ.pop("METASCIENCE_INFERENCE_THREADS", None)
            else:
                os.environ["METASCIENCE_INFERENCE_THREADS"] = previous
            HostLeases().resident(
                f"docling-{os.getpid()}", os.getpid(), psutil.Process().memory_info().rss
            )


def ocr_options(device):
    from docling.datamodel.pipeline_options import RapidOcrOptions

    cuda = device.startswith("cuda")
    # RapidOCR 3 reads EngineConfig, not the older Det/Cls/Rec.use_cuda
    # fields still written by Docling 2.119. Set the consumed controls.
    params = {
        "EngineConfig.onnxruntime.use_cuda": cuda,
        "EngineConfig.onnxruntime.use_dml": False,
        "EngineConfig.onnxruntime.use_coreml": False,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.intra_op_num_threads": int(
            os.environ.get("METASCIENCE_INFERENCE_THREADS", "4")
        ),
        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": int(device.split(":")[1]) if cuda else 0,
        "EngineConfig.onnxruntime.cuda_ep_cfg.use_tf32": False,
        "EngineConfig.onnxruntime.cuda_ep_cfg.gpu_mem_limit": int(
            os.environ.get("METASCIENCE_WORKER_DEVICE_BYTES", str(2**63 - 1))
        ),
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_use_max_workspace": False,
        "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": "kSameAsRequested",
    }
    return RapidOcrOptions(backend="onnxruntime", rapidocr_params=params)


def verify_converter(converter, device):
    from pathlib import Path
    from .devices import _file_hash

    sessions = []
    for pipeline in converter.initialized_pipelines.values():
        reader = getattr(getattr(pipeline, "ocr_model", None), "reader", None)
        if reader is None:
            raise RuntimeError(
                "Docling OCR engine is absent or no longer exposes verifiable sessions"
            )
        for name in ("text_det", "text_cls", "text_rec"):
            session = getattr(getattr(reader, name), "session").session
            providers = session.get_providers()
            if device.startswith("cuda") and providers[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"Docling {name} silently selected {providers}; CUDA required")
            if device == "cpu" and providers != ["CPUExecutionProvider"]:
                raise RuntimeError(f"Docling {name} violates forced CPU execution: {providers}")
            path = Path(session._model_path)
            sessions.append(
                dict(
                    stage=name,
                    providers=providers,
                    options=session.get_provider_options(),
                    model_sha256=_file_hash(
                        str(path), path.stat().st_size, path.stat().st_mtime_ns
                    ),
                )
            )
    if not sessions:
        raise RuntimeError("Docling did not initialize an OCR pipeline")
    return dict(ocr="rapidocr_onnx", sessions=sessions)


#: One Docling conversion at a time on the accelerator, machine-wide (Dan,
#: 2026-10-01): when several papers convert at once, one takes the GPU and
#: the others run on the CPU immediately rather than queueing for it.
import threading as _threading

_GPU_SLOT = _threading.Lock()


@contextlib.contextmanager
def gpu_slot():
    """Yields True when this conversion holds the machine's Docling GPU slot,
    False when another conversion (this process or another) has it. Never
    waits: the caller runs on the CPU instead."""
    if not _GPU_SLOT.acquire(blocking=False):
        yield False
        return
    try:
        from .devices import cache_root
        path = cache_root() / "document-gpu.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as handle:
            try:
                if os.name == "nt":
                    import msvcrt
                    if handle.seek(0, 2) == 0:
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        _GPU_SLOT.release()


def cpu_overflow(execution):
    """The CPU execution a conversion uses when the GPU slot is taken. Its
    identity is the ordinary CPU one, so its cache is the CPU cache."""
    from .contracts import Execution
    from .devices import versions
    return Execution(execution.requested, "cpu", "document", "gpu_busy_cpu_overflow", versions(), True)
