"""Standalone offline tests never inherit production database settings."""
import asyncio
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def no_operator_model_store(monkeypatch, tmp_path_factory):
    """No test may reach the OPERATOR's installed panel-detector model.

    `model_store.discover_panel_detector_onnx` looks in
    `$XDG_DATA_HOME/metascience-observatory/models/panel_detector`, so on a
    machine with a model installed a test that deleted
    METASCIENCE_PANEL_DETECTOR_ONNX to mean "no model" would still find one --
    and `test_run_sweep_learned_without_model_raises_before_spawning` did
    exactly that the moment discovery shipped. Isolate the SOURCE: point
    XDG_DATA_HOME at an empty directory, so "no model configured" means the
    same thing on every machine. A test that wants a model still sets the
    environment variable or passes a path explicitly.
    """
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("xdg")))


@pytest.fixture(autouse=True)
def _no_operator_workbench_cache(monkeypatch, tmp_path_factory):
    """No test may write the operator's workbench caches.

    Every sealed archive notifies `workbench.notifications.published`, which
    writes to `cache_path()` and `image_path()` whenever those files exist.
    The explicit variables win over XDG_DATA_HOME, so the XDG guard above
    only protected the real caches by accident; before it, pytest tmp
    folders reached ~4,200 `roots` rows there (measured 2026-09-26). Point
    both at files that do not exist, so a notification is a no-op. A test
    that wants a cache creates its own `Catalog(tmp_path / ...)`.
    """
    base = tmp_path_factory.mktemp("workbench")
    monkeypatch.setenv("METASCIENCE_WORKBENCH_DB", str(base / "workbench.sqlite3"))
    monkeypatch.setenv("METASCIENCE_IMAGE_REVIEW_DB", str(base / "image-review.sqlite3"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from metascience_observatory_image_analysis import db_push, integration
    monkeypatch.setattr(db_push, "resolve_db_url", lambda *a, **k: None)
    monkeypatch.setenv("METASCIENCE_NO_DB_PUSH", "1")
    monkeypatch.setenv("METASCIENCE_GROK_SKIP_FOLDER_TRUST", "1")
    monkeypatch.setattr(integration, "notify_published", None)
    original = asyncio.create_subprocess_exec
    async def guarded(program, *args, **kwargs):
        if Path(str(program)).name in {"codex", "claude", "grok"}:
            raise AssertionError("Unmocked model execution in offline tests")
        return await original(program, *args, **kwargs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", guarded)


@pytest.fixture(autouse=True)
def _no_operator_text_ocr(monkeypatch):
    """Detector unit tests must not depend on installed OCR or spawn Tesseract.

    OCR localization tests explicitly supply a deterministic adapter. Real OCR
    acceptance is a separate archived-fixture replay, with engine provenance.
    """
    from metascience_observatory_image_analysis.image_forensics import text_support
    original = text_support.capability
    monkeypatch.setattr(text_support, 'capability', lambda: (None, 'offline test'))
    return original


@pytest.fixture(scope="session", autouse=True)
def _session_portable_environment(tmp_path_factory):
    """The function-level fixtures below isolate each TEST; this isolates
    everything that runs before them. Module- and session-scoped fixtures
    (19 files) are built before any function-level autouse fixture, so they
    used to run with the workstation's environment: GPU devices, `enforce`
    text exclusion and the operator's compute cache. MEASURED 2026-10-01:
    `test_copy_move_wiring.py`'s module fixture attached to the PRODUCTION
    GPU broker serving a live author run and queued behind it for minutes."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("METASCIENCE_DEVICE", "cpu")
        for workload in ("CRAFT", "PANEL", "DOCUMENT", "VIDEO"):
            mp.delenv(f"METASCIENCE_{workload}_DEVICE", raising=False)
        mp.setenv("METASCIENCE_COMPUTE_CACHE", str(tmp_path_factory.mktemp("session_compute")))
        mp.setenv("METASCIENCE_TEXT_EXCLUSION", "off")
        mp.setenv("METASCIENCE_FREEZE", "0")
        mp.setenv("METASCIENCE_FROZEN_CODE_DIR", str(tmp_path_factory.mktemp("session_frozen")))
        # The search checkpoints and pair-feature stores live under the XDG
        # CACHE dir; a test once wrote rows into the operator's 27 GB
        # within-clones.sqlite (2026-10-01). Models live under XDG DATA,
        # which stays the operator's so tests that use an installed model can.
        mp.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("session_xdg_cache")))
        # The search checkpoint store is opt-in (2026-11-06); test the default.
        mp.delenv("METASCIENCE_SEARCH_CHECKPOINTS", raising=False)
        yield


@pytest.fixture(autouse=True)
def _no_operator_craft(monkeypatch):
    """CRAFT acceptance is explicit; unit tests never load operator weights."""
    monkeypatch.setenv("METASCIENCE_TEXT_EXCLUSION", "off")


@pytest.fixture(autouse=True)
def _portable_compute_reference(monkeypatch, tmp_path):
    """Unit tests cannot inherit a workstation's GPU qualification or overrides."""
    monkeypatch.setenv("METASCIENCE_DEVICE", "cpu")
    monkeypatch.setenv("METASCIENCE_COMPUTE_CACHE", str(tmp_path / "compute"))
    for workload in ("CRAFT", "PANEL", "DOCUMENT", "VIDEO"):
        monkeypatch.delenv(f"METASCIENCE_{workload}_DEVICE", raising=False)


@pytest.fixture(autouse=True)
def _no_frozen_reexec(monkeypatch, tmp_path_factory):
    """A CLI test must not snapshot the package and `execve` the test process.
    The freezing verbs read METASCIENCE_FREEZE=0 as a loud, recorded opt-out;
    `test_frozen_code.py` removes it to exercise the freeze itself. Snapshots
    a test does make go to a temporary root, never the operator's cache."""
    monkeypatch.setenv("METASCIENCE_FREEZE", "0")
    monkeypatch.setenv("METASCIENCE_FROZEN_CODE_DIR", str(tmp_path_factory.mktemp("frozen_code")))
    for name in ("METASCIENCE_FROZEN_CODE", "METASCIENCE_FROZEN_CODE_EXEC"):
        monkeypatch.delenv(name, raising=False)
