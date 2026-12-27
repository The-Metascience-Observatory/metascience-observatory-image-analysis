"""Capability checks scoped to images; no statistical registry or MCP server."""
import importlib.util
import shutil


class PreflightError(RuntimeError):
    """The requested image workflow cannot execute in this environment."""


def checks(backend=None):
    rows = []
    for name in ("numpy", "scipy", "PIL", "fitz", "cv2", "docling", "psutil"):
        rows.append({"name": name, "required": True,
                     "available": importlib.util.find_spec(name) is not None})
    if backend is not None:
        from .llm_backend import resolve_backend
        be = resolve_backend(backend) if isinstance(backend, str) else backend
        rows.append({"name": be.binary, "required": True,
                     "available": shutil.which(be.binary) is not None})
    from .extraction.ocr import engine_status
    rows.append({"name": "ocr", "required": False, "detail": engine_status()})
    from .image_forensics.text_regions import model_path, policy
    weights = model_path()
    rows.append({"name":"craft_text_localization", "required":False,
                 "available":importlib.util.find_spec('easyocr') is not None and weights.is_file(),
                 "detail":{"weights":str(weights), "policy":policy('transformed'),
                           "unavailable_behavior":"Activated visual consumers remain incomplete; exact identity continues"}})
    from .compute.devices import resolve
    for workload in ('craft', 'panel', 'document'):
        try:
            execution = resolve(workload)
            rows.append({'name': 'compute_'+workload, 'required': False, 'available': True,
                         'detail': execution.record()})
        except Exception as exc:
            rows.append({'name': 'compute_'+workload, 'required': False, 'available': False,
                         'detail': {'reason': str(exc)}})
    rows.append({"name": "ffmpeg", "required": False,
                 "available": shutil.which("ffmpeg") is not None})
    return rows


def assert_ready(backend=None):
    missing = [r["name"] for r in checks(backend)
               if r["required"] and not r.get("available")]
    if missing:
        raise PreflightError("Image analysis dependencies unavailable: " + ", ".join(missing))
