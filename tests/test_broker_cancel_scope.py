"""One paper's cancel must not cancel the sweep.

Every paper process of a sweep shares one broker run. When a paper timed out,
its localization stage cancelled that whole run, so every later paper was
refused at admission ("run cancelled during admission"): 1,826 of 1,878
papers on the Retraction Watch corpus, 2026-12-04.
"""
import os
import threading

import pytest

from metascience_observatory_image_analysis.compute import broker
from metascience_observatory_image_analysis.compute.contracts import ExecutionCancelled

GIB = 1024**3


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    s = broker.Broker(tmp_path)
    s.register("sweep", os.getpid(), 2, 2 * GIB)
    yield s
    s.close()


def test_paper_cancel_sets_only_its_own_requests(service):
    mine, other = threading.Event(), threading.Event()
    service.cancellations["sweep"] = {mine: 111, other: 222}
    service.cancel("sweep", 111)
    assert mine.is_set() and not other.is_set()
    assert not service.runs["sweep"].get("cancelled")


def test_other_papers_are_still_admitted_after_one_paper_cancels(service):
    service.cancel("sweep", 999999)
    key, count = service.acquire("sweep", 1, 1024**2, os.getpid())
    try:
        assert count == 1
    finally:
        service.release(key)


def test_run_wide_cancel_still_refuses_admission(service):
    service.cancel("sweep")
    with pytest.raises(ExecutionCancelled):
        service.acquire("sweep", 1, 1024**2, os.getpid())


def test_paper_scoped_client_cancels_with_its_own_pid():
    from metascience_observatory_image_analysis.image_forensics.image_resources import (
        _PaperScopedClient,
    )

    calls = []

    class Proxy:
        def cancel(self, pid=None):
            calls.append(pid)

    _PaperScopedClient(Proxy()).cancel()
    assert calls == [os.getpid()]
