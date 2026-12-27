"""The per-paper image child, behind a check that the detector it RAN is the
detector its stamp NAMES.

`python -m metascience_observatory_image_analysis.image_forensics.track_launcher
<image_track arguments>` is what a sweep starts for each paper. It reads the
detector fingerprint from the files on disk BEFORE importing `image_track` (the
fingerprinted files are found by parsing `retain.py`, not importing it), refuses
if that differs from the fingerprint in the `--stamp-json` it was handed, runs
`image_track.main`, and recomputes the fingerprint before every write that
would publish the answer (archive capture, retained artefacts) and again at
exit. Any difference exits `CODE_CHANGED_EXIT` with `CODE_CHANGED_MARKER` as
the last stderr line, and the parent files the paper as the named failure
`code_changed` -- never `ran` -- so the next run redoes it.

WHY. 2026-09-30: the sweep stamped every paper with the fingerprint it
computed once at launch, while each child imported whatever was on disk when
it started. A peer's edit five minutes in put 19 papers' ungated answers under
the gated stamp, and nothing in the run noticed. A frozen snapshot
(`frozen_code.py`) makes that impossible for a frozen run; this check is what
catches it for a run that is not frozen, and proves it for one that is.

`image_track.py` is fingerprinted, so this check lives here: editing the
detector's driver to add a guard would itself move every stamp.
"""
from __future__ import annotations

import json
import sys

#: Distinct from image_track's own exits (0 ran/refused, 2 usage, 3 crash).
CODE_CHANGED_EXIT = 86
CODE_CHANGED_MARKER = "IMAGE_TRACK_CODE_CHANGED"
#: The subtype the parent records (`retain.TRACK_FAILURES`).
SUBTYPE = "code_changed"


class CodeChanged(RuntimeError):
    """The detector on disk is not the one this child started with."""


def _expected(argv: list[str]) -> str | None:
    if "--stamp-json" not in argv:
        return None
    try:
        stamp = json.loads(argv[argv.index("--stamp-json") + 1])
        return str(stamp["detector"]["fingerprint"])
    except (IndexError, ValueError, KeyError, TypeError):
        return None


def _report(why: str) -> int:
    # LAST line of stderr: the parent keeps only a tail of it.
    print(f"image_track: {why}", file=sys.stderr)
    print(CODE_CHANGED_MARKER, file=sys.stderr, flush=True)
    return CODE_CHANGED_EXIT


def main(argv: list[str] | None = None) -> int:
    from .frozen_code import disk_fingerprint

    argv = list(sys.argv[1:] if argv is None else argv)
    before = disk_fingerprint()
    expected = _expected(argv)
    if expected and before != expected:
        return _report(f"detector fingerprint on disk {before[:12]} is not the stamp's "
                       f"{expected[:12]}; nothing was run under that stamp")
    changed: list[str] = []

    def check(where: str) -> None:
        now = disk_fingerprint()
        if now != before:
            changed.append(f"{where}: {before[:12]} -> {now[:12]}")
            raise CodeChanged(f"detector code changed during this paper ({changed[-1]}); "
                              "the answer is not published")

    # Guard the two writes that publish an answer. Both are looked up through
    # their module globals at call time (image_track imports retain_paper
    # inside main; history_runtime calls capture_images by module name), so
    # wrapping the module attribute is enough. A missing attribute raises
    # here, loudly: a renamed writer must not leave the guard silently off.
    from .. import history_runtime
    from . import retain

    def guarded(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            check(name)
            return original(*args, **kwargs)
        setattr(module, name, wrapper)

    guarded(history_runtime, "capture_images")
    guarded(retain, "retain_paper")

    from . import image_track
    rc = image_track.main(argv)
    try:
        check("exit")
    except CodeChanged:
        pass
    if changed:
        return _report("; ".join(changed))
    return rc


if __name__ == "__main__":
    sys.exit(main())
