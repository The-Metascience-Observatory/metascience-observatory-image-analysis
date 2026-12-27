"""Haiku vision pass over a copy-move red/green overlay.

Two transports, same contract:

  * ``openrouter`` -- one HTTP chat-completions call with the PNG inline
  * ``claude`` -- ``claude -p --model haiku`` with ``Read`` on the overlay
    file (the Claude Code CLI already on this machine)

Pick with ``backend=`` / ``METASCIENCE_COPYMOVE_BACKEND`` / whichever
credential is present (OpenRouter key, then ``claude`` on PATH).

DOWNGRADE ONLY, same as ``agent._apply_image_adjudication``: ``explained``
sets ``duplication_evidence`` False; any other verdict, a parse failure, a
missing key, or a transport error leaves the hit standing.

Not wired into ``analyze_paper_images``.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zlib
import struct
from pathlib import Path
from typing import Any, Callable, Optional

from .copy_move import _bbox_aspect, _bbox_overlap_frac, render_overlay

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "anthropic/claude-haiku-4.5"
CLAUDE_CLI_MODEL = "haiku"

VERDICTS = frozenset({"explained", "unexplained", "insufficient_evidence"})
CATEGORIES = frozenset({
    "chart_furniture",
    "plot_template",
    "same_field_different_channel",
    "same_mw_or_lane_grid",
    "none",
})
_CLEARS = frozenset({"explained"})

_BACKEND_ALIASES = {
    "openrouter": "openrouter",
    "or": "openrouter",
    "claude": "claude",
    "cli": "claude",
    "claude-cli": "claude",
    "claude_code": "claude",
}

SYSTEM = """You are a forensic-image reviewer. You see ONE figure with two boxes: RED = source region, GREEN = copy region, as proposed by a copy-move detector.

Your job is to say whether the boxed match is a benign figure element or a possible paste of photographic content. You may only EXPLAIN AWAY a match. You may not accuse authors of misconduct. You may not invent additional boxes.

Choose exactly one:
- chart_furniture: axes, ticks, legends, scale bars, panel titles, chart borders
- plot_template: plasmid maps, construct cartoons, domain diagrams, shared schematic backbone
- same_field_different_channel: two rows/columns of one grid (e.g. FITC vs merge, DAPI vs overlay)
- same_mw_or_lane_grid: neighbouring lanes or a molecular-weight row of one blot, including loading-control bands that look alike by biology
- none: compact irregular photographic region that is not explained by the above; a human should look. Verdict unexplained.

Return ONLY JSON: {"verdict": "explained"|"unexplained"|"insufficient_evidence", "category": "...", "explanation": "one or two sentences"}."""

JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "category", "explanation"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": sorted(VERDICTS),
        },
        "category": {
            "type": "string",
            "enum": sorted(CATEGORIES),
        },
        "explanation": {"type": "string"},
    },
}


def _png_rgb(rgb) -> bytes:
    """Minimal 8-bit RGB PNG, stdlib only."""
    import numpy as np
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def overlay_png_bytes(gray, regions: list[dict] | None) -> bytes:
    """PNG bytes of the red/green overlay."""
    return _png_rgb(render_overlay(gray, regions))


def overlay_stats(hit: dict) -> dict[str, Any]:
    """Numbers the model must not re-measure, taken from the detector hit."""
    regs = hit.get("regions") or []
    src = (regs[0] or {}).get("bbox") if regs else None
    copy = (regs[1] or {}).get("bbox") if len(regs) > 1 else None
    overlap = aspect = None
    if src and copy and len(src) == 4 and len(copy) == 4:
        overlap = round(_bbox_overlap_frac(src, copy), 3)
        aspect = round(_bbox_aspect(*copy), 2)
    return {
        "offset": hit.get("offset"),
        "area_px": hit.get("area_px"),
        "mean_ncc": hit.get("mean_ncc"),
        "overlap": overlap,
        "aspect": aspect,
        "panel_kind": (hit.get("panel_kind") or {}).get("kind"),
    }


def _user_text(stats: dict) -> str:
    return (
        "Red box = source, green box = copy.\n"
        f"Detector offset={stats.get('offset')}, area_px={stats.get('area_px')}, "
        f"mean_ncc={stats.get('mean_ncc')}, box_overlap={stats.get('overlap')}, "
        f"box_aspect={stats.get('aspect')}, panel_kind={stats.get('panel_kind')}.\n"
        "JSON only."
    )


def resolve_backend(name: Optional[str] = None) -> Optional[str]:
    """``openrouter`` | ``claude`` | None if neither is configured."""
    raw = (name or os.environ.get("METASCIENCE_COPYMOVE_BACKEND") or "").strip().lower()
    if raw:
        return _BACKEND_ALIASES.get(raw, raw)
    if (os.environ.get("OPENROUTER_API_KEY") or "").strip():
        return "openrouter"
    if shutil.which("claude"):
        return "claude"
    return None


def _extract_json(text: str) -> Optional[dict]:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    else:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start:end + 1]
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _insufficient(reason: str, **extra) -> dict[str, Any]:
    out = {
        "verdict": "insufficient_evidence",
        "category": "none",
        "explanation": reason,
        "model": extra.get("model"),
        "backend": extra.get("backend"),
        "images_read": extra.get("images_read") or [],
    }
    out.update({k: v for k, v in extra.items() if k not in out})
    return out


def _normalise(obj: dict, *, model: str, images_read: list,
               backend: Optional[str] = None) -> dict[str, Any]:
    verdict = str(obj.get("verdict") or "")
    category = str(obj.get("category") or "none")
    if verdict not in VERDICTS:
        return _insufficient(
            f"model returned unknown verdict {verdict!r}; hit left standing",
            model=model, backend=backend, images_read=images_read, raw=obj)
    if category not in CATEGORIES:
        category = "none"
    if verdict in _CLEARS and category == "none":
        return _insufficient(
            "explained with category none; a clear needs a named benign class",
            model=model, backend=backend, images_read=images_read, raw=obj)
    if verdict == "unexplained":
        category = "none"
    return {
        "verdict": verdict,
        "category": category,
        "explanation": str(obj.get("explanation") or "")[:800],
        "model": model,
        "backend": backend,
        "images_read": images_read,
    }


def _post_http(url: str, headers: dict, payload: dict, *,
               timeout: int = 60,
               post: Optional[Callable] = None,
               ) -> tuple[Optional[dict], Optional[str]]:
    """(body_json, error_reason). Exactly one is set."""
    if post is not None:
        try:
            body = post(payload)
        except Exception as exc:  # noqa: BLE001 -- named, never a run-breaker
            return None, f"{type(exc).__name__}: {exc}"
        if isinstance(body, dict):
            return body, None
        if isinstance(body, str):
            return {"choices": [{"message": {"content": body}}]}, None
        return None, "injected post() did not return a dict"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300] if hasattr(exc, "read") else b""
        return None, f"http_{exc.code}: {detail.decode('utf-8', 'replace')}"
    except urllib.error.URLError as exc:
        return None, f"unreachable: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    try:
        return json.loads(raw.decode("utf-8")), None
    except json.JSONDecodeError as exc:
        return None, f"unparseable response: {exc}"


def _text_from_body(body: dict) -> str:
    """OpenRouter, Anthropic Messages, or Claude CLI --json result."""
    if not isinstance(body, dict):
        return str(body or "")
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        msg = (choices[0] or {}).get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(p.get("text") or "") for p in content
                if isinstance(p, dict))
    chunks = []
    for block in body.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            chunks.append(str(block.get("text") or ""))
    if chunks:
        return "\n".join(chunks)
    result = body.get("result")
    if isinstance(result, dict):
        return json.dumps(result)
    if isinstance(result, str):
        return result
    return ""


def _openrouter_payload(png: bytes, stats: dict, model: str) -> dict:
    b64 = base64.b64encode(png).decode("ascii")
    return {
        "model": model,
        "max_tokens": 400,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": _user_text(stats)},
            ]},
        ],
    }


def _call_openrouter(png: bytes, stats: dict, *, model: str, timeout: int,
                     post: Optional[Callable], api_key: Optional[str],
                     ) -> tuple[Optional[dict], Optional[str], str]:
    key = api_key or os.environ.get("OPENROUTER_API_KEY") or ""
    if post is None and not key.strip():
        return None, "OPENROUTER_API_KEY is not set", model
    payload = _openrouter_payload(png, stats, model)
    headers = {
        "authorization": f"Bearer {key}" if key else "",
        "content-type": "application/json",
    }
    body, err = _post_http(OPENROUTER_URL, headers, payload,
                           timeout=timeout, post=post)
    return body, err, model


def _claude_argv(overlay: Path, model: str) -> list[str]:
    return [
        "claude",
        "-p",
        "--bare",
        "--model", model,
        "--effort", "low",
        "--max-turns", "4",
        "--output-format", "json",
        "--json-schema", json.dumps(JSON_SCHEMA),
        "--allowedTools", "Read",
        "--disallowedTools",
        "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch,Task,Agent",
        "--permission-mode", "bypassPermissions",
        "--system-prompt", SYSTEM,
        "--add-dir", str(overlay.parent.resolve()),
    ]


def _claude_prompt(overlay: Path, stats: dict) -> str:
    return (
        f"Open this image with the Read tool: {overlay.resolve()}\n"
        "You must Read that file before judging. It is the red/green overlay.\n"
        + _user_text(stats)
    )


def _run_claude_cli(overlay: Path, stats: dict, *, model: str, timeout: int,
                    run_cli: Optional[Callable],
                    ) -> tuple[Optional[dict], Optional[str], str]:
    argv = _claude_argv(overlay, model)
    prompt = _claude_prompt(overlay, stats)
    if run_cli is not None:
        try:
            out = run_cli(argv, prompt)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}", model
        if isinstance(out, dict):
            return out, None, model
        if isinstance(out, str):
            return {"result": out}, None, model
        if isinstance(out, tuple) and len(out) >= 1:
            stdout = out[0]
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", "replace")
            try:
                return json.loads(stdout), None, model
            except json.JSONDecodeError:
                return {"result": stdout}, None, model
        return None, "injected run_cli() returned an unusable value", model

    binary = shutil.which("claude")
    if not binary:
        return None, "claude CLI is not on PATH", model
    argv = [binary] + argv[1:]
    try:
        proc = subprocess.run(
            argv, input=prompt, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"claude CLI timed out after {timeout}s", model
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}", model
    if proc.returncode != 0 and not (proc.stdout or "").strip():
        err = (proc.stderr or proc.stdout or "").strip()[:400]
        return None, f"claude CLI exited {proc.returncode}: {err or 'no output'}", model
    stdout = proc.stdout or ""
    try:
        return json.loads(stdout), None, model
    except json.JSONDecodeError:
        parsed = _extract_json(stdout)
        if parsed:
            return parsed, None, model
        return {"result": stdout}, None, model


def _prepare_image(image: str | Path | bytes
                   ) -> tuple[Optional[bytes], Optional[str], Optional[Path], Optional[str]]:
    """(png_bytes, label, path_if_any, error)."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            return None, None, None, f"overlay not on disk: {path}"
        png = path.read_bytes()
        if not png:
            return None, None, None, "empty overlay"
        return png, str(path), path, None
    png = image
    if not png:
        return None, None, None, "empty overlay"
    return png, "overlay.png", None, None


def adjudicate_copy_move_overlay(
    image: str | Path | bytes,
    stats: Optional[dict] = None,
    *,
    backend: Optional[str] = None,
    model: Optional[str] = None,
    post: Optional[Callable] = None,
    run_cli: Optional[Callable] = None,
    api_key: Optional[str] = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Judge one red/green overlay. Never raises on a missing key or fault.

    ``backend``: ``openrouter`` or ``claude``. ``post`` injects OpenRouter
    HTTP; ``run_cli`` injects the Claude Code CLI. Without a configured
    transport the verdict is ``insufficient_evidence``.
    """
    if backend:
        chosen = resolve_backend(backend)
    elif post is not None:
        chosen = "openrouter"
    elif run_cli is not None:
        chosen = "claude"
    else:
        chosen = resolve_backend(None)

    png, label, path, err = _prepare_image(image)
    if err:
        return _insufficient(err, backend=chosen)
    assert png is not None and label is not None
    stats = stats or {}

    if chosen not in ("openrouter", "claude"):
        return _insufficient(
            "set METASCIENCE_COPYMOVE_BACKEND to openrouter or claude, "
            "or export OPENROUTER_API_KEY, or install the claude CLI",
            backend=chosen)

    if chosen == "openrouter":
        model_name = model or os.environ.get("METASCIENCE_COPYMOVE_HAIKU_MODEL") or OPENROUTER_MODEL
        body, terr, model_name = _call_openrouter(
            png, stats, model=model_name, timeout=timeout,
            post=post, api_key=api_key)
    else:
        model_name = model or os.environ.get("METASCIENCE_COPYMOVE_HAIKU_MODEL") or CLAUDE_CLI_MODEL
        if path is None:
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            try:
                tmp.write(png)
                tmp.close()
                path = Path(tmp.name)
                body, terr, model_name = _run_claude_cli(
                    path, stats, model=model_name, timeout=timeout,
                    run_cli=run_cli)
            finally:
                try:
                    path.unlink()
                except OSError:
                    pass
            label = str(path)
        else:
            body, terr, model_name = _run_claude_cli(
                path, stats, model=model_name, timeout=timeout,
                run_cli=run_cli)

    if terr:
        return _insufficient(terr, model=model_name, backend=chosen,
                             images_read=[label])
    text = _text_from_body(body or {})
    parsed = _extract_json(text) or (
        body if isinstance(body, dict) and "verdict" in body else None)
    if not parsed:
        return _insufficient(
            "model did not return JSON", model=model_name, backend=chosen,
            images_read=[label], raw_text=text[:500])
    return _normalise(parsed, model=model_name, images_read=[label],
                      backend=chosen)


def apply_copy_move_adjudication(hit: dict, verdict: dict) -> dict:
    """Attach `verdict` to a detector hit. DOWNGRADE ONLY.

    `explained` releases the hit from duplication evidence. Every other
    outcome, including a missing image list, leaves `duplication_evidence`
    as the detector set it.
    """
    out = dict(hit)
    record = {
        "verdict": verdict.get("verdict"),
        "category": verdict.get("category"),
        "explanation": verdict.get("explanation"),
        "model": verdict.get("model"),
        "backend": verdict.get("backend"),
        "images_read": list(verdict.get("images_read") or []),
    }
    if record["verdict"] in _CLEARS and not record["images_read"]:
        record["verdict"] = "insufficient_evidence"
        record["demoted_because"] = (
            "cleared without an overlay; a group adjudicated unseen "
            "is not adjudicated")
    out["adjudication"] = record
    if record["verdict"] in _CLEARS:
        out["duplication_evidence"] = False
        out["kind_before_adjudication"] = hit.get("kind") or "copy_move"
        out["kind"] = record["category"] or "chart_furniture"
        extra = record["explanation"] or "overlay adjudicator"
        sent = out.get("sentence") or ""
        out["sentence"] = (sent + " Overlay adjudicator: " + extra).strip()
    return out


def adjudicate_hit(gray, hit: dict, *,
                   overlay_path: Optional[Path] = None,
                   **kw) -> dict:
    """Render overlay, call Haiku, apply. No-op when `hit` did not fire."""
    if not hit.get("found"):
        return dict(hit)
    png = overlay_png_bytes(gray, hit.get("regions"))
    if overlay_path is not None:
        overlay_path = Path(overlay_path)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_path.write_bytes(png)
        image: str | Path | bytes = overlay_path
    else:
        image = png
    verdict = adjudicate_copy_move_overlay(image, overlay_stats(hit), **kw)
    return apply_copy_move_adjudication(hit, verdict)
