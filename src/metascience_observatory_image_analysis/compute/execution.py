"""Consumer dispatch and explicit, bounded fallback policy."""

import os
import sys
import time

from .devices import resolve, discover
from .contracts import (BackendUnavailable, Execution, ExecutionCancelled, QueueFull,
                        WorkerCodeMismatch)

_memory_backoff = {}


def in_worker():
    return os.environ.get("METASCIENCE_COMPUTE_WORKER") == "1"


#: How long a full queue is waited out (back-pressure) before the automatic
#: path falls back, and before a fallback that meets a full queue gives up.
QUEUE_WAIT_S = 120.0


def _submit(client, task, owner_pid, wait_s):
    """`client.execute`, waiting out a full device queue for up to `wait_s`.
    A full queue is back-pressure from other papers, not a fact about this
    image: answering it with an unavailable mask excluded the panel."""
    deadline = time.monotonic() + wait_s
    delay = 0.25
    while True:
        try:
            return client.execute(task, owner_pid)
        except QueueFull:
            if time.monotonic() + delay > deadline:
                raise
            time.sleep(delay)
            delay = min(2.0, delay * 2)


def run(workload, inputs, *, execution=None, client=None, timeout=180, owner_pid=None):
    execution = execution or resolve(workload)
    if execution.device == "cpu":
        raise BackendUnavailable("CPU execution belongs to the existing CPU consumer")
    from .broker import connect

    hardware = next((x for x in discover()["devices"] if x["device"] == execution.device), None)
    if not hardware:
        raise BackendUnavailable(f"Device {execution.device} disappeared")
    options = {}
    if workload == "craft" and inputs.get("path"):
        import numpy as np
        from .profiles import batch_policy

        shape = np.load(inputs["path"], mmap_mode="r", allow_pickle=False).shape
        options.update(batch_policy(execution, hardware, shape))
    for env, key in [
        ("METASCIENCE_GPU_MEMORY_BYTES", "gpu_memory_bytes"),
        ("METASCIENCE_GPU_RESERVE_BYTES", "gpu_reserve_bytes"),
    ]:
        if env in os.environ:
            options[key] = int(os.environ[env])
    task = dict(
        workload=workload,
        execution=execution.record(),
        hardware=hardware,
        timeout=timeout,
        **inputs,
        **options,
    )
    backoff_key = (
        workload,
        execution.device,
        options.get("gpu_memory_bytes"),
        options.get("gpu_reserve_bytes"),
    )
    wait_s = min(float(timeout), QUEUE_WAIT_S)
    try:
        client = client or connect()
        deadline, reason = _memory_backoff.get(backoff_key, (0, ""))
        if execution.requested == "auto" and deadline > time.monotonic():
            raise MemoryError(f"accelerator memory backoff: {reason}")
        try:
            return _submit(client, task, owner_pid, wait_s)
        except MemoryError as exc:
            # The broker REAPED a model process whose cached allocations grew
            # past its share after the fact; the next attempt gets a fresh
            # one (or another lane). Answering that with the CPU, plus a 60 s
            # backoff, sent every CRAFT request of five papers to the single
            # CPU lane for two minutes (2026-10-01, 4-19 s per image). Retry
            # the device once; a second failure takes the ordinary path.
            if "worker reaped" not in str(exc):
                raise
            return _submit(client, task, owner_pid, wait_s)
    except ExecutionCancelled:
        raise
    except (RuntimeError, MemoryError, TimeoutError, OSError, EOFError) as exc:
        if execution.requested != "auto":
            raise
        if isinstance(exc, MemoryError) and not str(exc).startswith("accelerator memory backoff:"):
            _memory_backoff[backoff_key] = (time.monotonic() + 60, str(exc))
        reason = f"accelerator_failed: {type(exc).__name__}: {exc}"
        try:
            # A dead connection, or a broker running another tree's worker
            # code: re-key from this process's code and environment. The
            # refreshed key names a different broker whenever the code
            # differs (`broker.service_key`).
            if client is None or isinstance(exc, (OSError, EOFError, WorkerCodeMismatch)):
                from .devices import versions

                client = connect(executable=sys.executable, refresh=True)
                runtime = versions()
            else:
                runtime = discover()["runtime"]
            fallback = Execution("auto", "cpu", workload, reason, runtime, True)
            if workload == "craft":
                from ..image_forensics.text_regions import signature

                task["signature"] = signature(fallback)
            task.update(execution=fallback.record(), hardware=None, batch_limit=1)
            result = _submit(client, task, owner_pid, wait_s)
        except ExecutionCancelled:
            raise
        except Exception as fallback_exc:  # noqa: BLE001 -- named, never bare
            # The fallback used to sit outside any handler, so its failure
            # surfaced as a bare error with the accelerator's reason lost.
            raise BackendUnavailable(
                f"{reason}; cpu_fallback_failed: {type(fallback_exc).__name__}: {fallback_exc}"
            ) from fallback_exc
        result["compute"]["fallback_reason"] = reason
        return result
