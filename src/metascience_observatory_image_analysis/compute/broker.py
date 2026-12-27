"""Authenticated host-local admission and persistent accelerator execution.

Only immutable file references and compact results cross the process boundary.
Endpoint files are private local cache data, never corpus/archive metadata.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import functools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.managers import BaseManager
from pathlib import Path

from ..atomicio import file_lock, atomic_write_text
from .contracts import BackendUnavailable, DeviceBudget, ExecutionCancelled, QueueFull, digest
from .devices import cache_root, gpu_python

PROTOCOL = 1
#: Pending requests admitted per DEVICE. Per device, not per broker: a full
#: accelerator queue must not also refuse the CPU fallback its overflow takes.
MAX_PENDING_PER_DEVICE = 64
#: The workloads whose implementation a worker executes. Their
#: `devices.workload_signature` (the same files that key qualification and
#: every localization signature) is part of the service key.
WORKER_WORKLOADS = ("craft", "panel", "document", "overlap")


def _alive(pid):
    import psutil

    return psutil.pid_exists(pid)


def _kill_pool(pool):
    if pool is None:
        return
    processes = list((pool._processes or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(0.5)
        if process.is_alive():
            process.kill()
    pool.shutdown(wait=True, cancel_futures=True)


class Broker:
    def __init__(self, root):
        from ..image_forensics.image_resources import ResourceBudget

        self.budget = ResourceBudget.host()
        from .leases import HostLeases

        self.host = HostLeases()
        self.device_leases = {}
        self.ram_leases = {}
        self.root = Path(root)
        self.condition = threading.Condition(threading.RLock())
        self.runs, self.leases = {}, {}
        # Per-run fair division of CPU slots between its paper processes.
        self.fair = {}
        self.pools, self.dispatchers = {}, {}
        self.resident, self.gpu_peaks = {}, {}
        self.startup_free = {}
        self.pending = 0
        self.pending_by_device = {}
        # Several resident model processes ("lanes") per large accelerator:
        # one process serialises its CPU pre/post-processing, so a single
        # lane left a 32 GB GPU mostly idle (2026-10-01: CRAFT 0.2-0.5 s per
        # panel in one process, the forward pass a small part of it).
        self.pending_by_lane = {}
        self.lane_counts = {}
        self.cancellations = {}
        self.pending_bytes = 0
        self.last_activity = time.monotonic()
        self.started = time.time()
        self.db = sqlite3.connect(self.root / "attempts.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (id TEXT PRIMARY KEY, task TEXT, owner INTEGER, state TEXT, reason TEXT, started REAL, finished REAL)"
        )
        self.db.execute(
            "UPDATE attempts SET state='interrupted', reason='broker restarted', finished=? WHERE state='running'",
            (time.time(),),
        )
        self.db.commit()
        self.db_lock = threading.Lock()

    def ping(self):
        return {"protocol": PROTOCOL, "pid": os.getpid(), "python": sys.executable}

    def register(self, run, pid, cpus, memory):
        with self.condition:
            self.runs[run] = {
                "pid": pid,
                "cpus": min(cpus, self.budget.cpus),
                "memory": min(memory, self.budget.memory_bytes),
            }
            return self.runs[run]

    def acquire(self, run, requested, memory, pid, power_of_two=False, cancellation=None):
        from ..image_forensics.image_resources import ADMISSION_DEADLINE_S, FairShare

        if requested < 1 or memory < 1:
            raise ValueError("Resource requests must be positive")
        deadline = time.monotonic() + ADMISSION_DEADLINE_S
        with self.condition:
            fair = self.fair.setdefault(run, FairShare())
            fair.enter(pid)
            try:
                return self._acquire_locked(
                    run, requested, memory, pid, power_of_two, cancellation, deadline, fair
                )
            finally:
                fair.leave(pid)
                self.condition.notify_all()

    def _acquire_locked(
        self, run, requested, memory, pid, power_of_two, cancellation, deadline, fair
    ):
        from ..image_forensics.image_resources import (
            ADMISSION_DEADLINE_S,
            _held_by_pid,
            memory_available,
        )

        while True:
            cap = self.runs.get(run) or self.runs["default"]
            if (
                cap.get("cancelled")
                or cancellation is not None
                and cancellation.is_set()
            ):
                raise ExecutionCancelled("run cancelled during admission")
            self.last_activity = time.monotonic()
            for key, lease in list(self.leases.items()):
                if not _alive(lease["pid"]):
                    del self.leases[key]
            cap = self.runs.get(run) or self.runs["default"]
            own = [x for x in self.leases.values() if x["run"] == run]
            resident_ram = sum(x.get("rss", 0) for x in self.resident.values())
            cpus = min(
                cap["cpus"] - sum(x["cpus"] for x in own),
                self.budget.cpus - sum(x["cpus"] for x in self.leases.values()),
            )
            available = min(
                cap["memory"] - sum(x["bytes"] for x in own),
                self.budget.memory_bytes
                - resident_ram
                - sum(x["bytes"] for x in self.leases.values()),
                int(0.75 * memory_available()),
            )
            held = _held_by_pid(own)
            allowance = fair.allowance(pid, cap["cpus"], held, _alive)
            count = min(requested, cpus, allowance, available // memory)
            if count > 0:
                if power_of_two:
                    count = max(n for n in (1, 2, 4) if n <= count)
                key = secrets.token_hex(16)
                admitted = self.host.acquire_cpu(
                    key, pid, count, memory, self.budget.cpus, self.budget.memory_bytes
                )
                if admitted and power_of_two:
                    rounded = max(n for n in (1, 2, 4) if n <= admitted)
                    if rounded != admitted:
                        self.host.release(key)
                        admitted = self.host.acquire_cpu(
                            key,
                            pid,
                            rounded,
                            memory,
                            self.budget.cpus,
                            self.budget.memory_bytes,
                        )
                if admitted:
                    self.leases[key] = dict(
                        run=run, cpus=admitted, bytes=admitted * memory, pid=pid
                    )
                    return key, admitted
            if memory > min(cap["memory"], self.budget.memory_bytes):
                raise MemoryError("Task exceeds host/run memory budget; incomplete")
            if not held.get(pid) and any(
                x["pid"] != pid and x["cpus"] > 0 for x in self.leases.values()
            ):
                # Waiting behind another live paper's stage -- in this run or
                # another run sharing the broker -- is progress.
                deadline = time.monotonic() + ADMISSION_DEADLINE_S
            if time.monotonic() >= deadline:
                raise TimeoutError("Shared compute admission exceeded 120 seconds; incomplete")
            self.condition.wait(0.2)

    def release(self, key):
        with self.condition:
            self.leases.pop(key, None)
            self.host.release(key)
            self.condition.notify_all()

    def cancel(self, run, pid=None):
        """Cancel `run`'s pending requests. With `pid`, only that requester's:
        a sweep's paper processes share one run, and one paper's timeout used
        to mark the whole run cancelled, so every later paper of the sweep was
        refused at admission (2026-12-04: 1,826 of 1,878 papers)."""
        with self.condition:
            if pid is None and run in self.runs:
                self.runs[run]["cancelled"] = True
            for event, owner in list(self.cancellations.get(run, {}).items()):
                if pid is None or owner == pid:
                    event.set()
            self.condition.notify_all()

    def _attempt(self, key, task, pid, state, reason=""):
        with self.db_lock:
            self.db.execute(
                "INSERT INTO attempts VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET state=excluded.state, reason=excluded.reason, finished=excluded.finished",
                (
                    key,
                    digest(task),
                    pid,
                    state,
                    reason,
                    time.time(),
                    time.time() if state != "running" else None,
                ),
            )
            self.db.commit()

    def execute(self, run, task, pid):
        device = task["execution"]["device"]
        # Pending jobs carry file references, but decoded input cost still bounds
        # admission. Do not accept unbounded large-image requests behind a model.
        paths = task.get("paths") or ([task["path"]] if task.get("path") else [])
        size = sum(Path(path).stat().st_size for path in paths)
        cancellation = threading.Event()
        submitted = time.monotonic()
        with self.condition:
            cap = self.runs.get(run) or self.runs["default"]
            if cap.get("cancelled"):
                raise ExecutionCancelled("run cancelled before submission")
            # Bound RPC requests too, not only the worker's internal queue.
            lanes = self._lanes(device, task.get("hardware"))
            if (self.pending_by_device.get(device, 0) >= MAX_PENDING_PER_DEVICE * lanes
                    or self.pending_bytes + size > self.budget.memory_bytes):
                raise QueueFull(f"{device} queue full ({self.pending_by_device.get(device, 0)} "
                                "pending); retryable, not a result")
            lane = device if lanes == 1 else min(
                (f"{device}#{i}" for i in range(lanes)),
                key=lambda name: self.pending_by_lane.get(name, 0))
            task = {**task, "lane": lane, "lanes": lanes}
            self.pending += 1
            self.pending_by_device[device] = self.pending_by_device.get(device, 0) + 1
            self.pending_by_lane[lane] = self.pending_by_lane.get(lane, 0) + 1
            self.pending_bytes += size
            self.cancellations.setdefault(run, {})[cancellation] = pid
            if lane not in self.dispatchers:
                from .dispatch import FairDispatcher

                self.dispatchers[lane] = FairDispatcher(combine=self._execute_batch)
            batch_limit = task.get("batch_limit", 1) if task["workload"] == "craft" else 1
            batch_key = (
                digest(
                    [
                        task.get("signature"),
                        task.get("shape"),
                        task.get("cache_root"),
                        task.get("gpu_memory_bytes"),
                        task.get("gpu_reserve_bytes"),
                        task.get("timeout"),
                    ]
                )
                if batch_limit > 1
                else None
            )
            future = self.dispatchers[lane].submit(
                run,
                self._execute,
                run,
                task,
                pid,
                cancellation,
                batch_key=batch_key,
                batch_limit=batch_limit,
                batch_sizes=task.get("batch_sizes", [1]),
            )
        try:
            while True:
                try:
                    result = future.result(timeout=0.2)
                    result["compute"]["total_seconds"] = time.monotonic() - submitted
                    return result
                except TimeoutError:
                    if future.done():
                        raise
                    if (
                        cancellation.is_set()
                        or not _alive(pid)
                        or time.monotonic() - submitted > task.get("timeout", 180) + 180
                    ):
                        cancellation.set()
                        if future.cancel():
                            raise ExecutionCancelled(
                                "request cancelled before execution; incomplete"
                            )
                        # A running worker is reaped by _execute before this RPC
                        # can release its queue slot or report failure.
        finally:
            with self.condition:
                self.pending -= 1
                self.pending_by_device[device] -= 1
                self.pending_by_lane[lane] -= 1
                self.pending_bytes -= size
                self.cancellations.get(run, {}).pop(cancellation, None)

    def _lanes(self, device, hardware=None):
        """Resident model processes for this device: one per 8 GiB of the
        CUDA device the task DECLARES (`hardware`, which `execution.run`
        always sends), at most 4; one on MPS, CPU, or with no declared
        hardware. `METASCIENCE_GPU_LANES` overrides; the count is fixed per
        broker once a device has been seen."""
        count = self.lane_counts.get(device)
        if count is None:
            count = 1
            override = os.environ.get("METASCIENCE_GPU_LANES", "").strip()
            if override:
                count = max(1, min(8, int(override)))
            elif device.startswith("cuda") and hardware:
                count = max(1, min(4, int(hardware.get("total_bytes", 0)) // (8 * 1024**3)))
            if device in ("cpu", "mps"):
                count = 1
            self.lane_counts[device] = count
        return count

    def _execute_batch(self, jobs):
        run, task, pid, _ = jobs[0]

        class Cancellation:
            def is_set(self):
                return any(cancel.is_set() or not _alive(owner) for _, _, owner, cancel in jobs)

        combined = {
            **task,
            "paths": [job[1]["path"] for job in jobs],
            "batch_owners": [job[2] for job in jobs],
            "device_peak_bytes": task.get("device_peak_bytes", 3 * 1024**3) * len(jobs),
        }
        result = self._execute(run, combined, pid, Cancellation())
        return [
            {**row, "compute": {**result["compute"], "batch_index": index}}
            for index, row in enumerate(result["records"])
        ]

    def _execute(self, run, task, pid, cancellation=None):
        from .worker import execute, memory_snapshot
        from .devices import _probe

        device = task["execution"]["device"]
        lane = task.get("lane") or device
        lanes = max(1, int(task.get("lanes") or 1))
        attempt = secrets.token_hex(16)
        self._attempt(attempt, task, pid, "running")
        if not _alive(pid) or cancellation is not None and cancellation.is_set():
            self._attempt(attempt, task, pid, "cancelled", "requester exited before admission")
            raise ExecutionCancelled("requester exited; task cancelled")
        key = None
        started = time.monotonic()
        try:
            # The same persistent dispatcher thread creates its model process.
            # Linux parent-death behavior must not depend on an ephemeral RPC thread.
            if lane not in self.pools:
                self.pools[lane] = ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"))
            pool = self.pools[lane]
            hardware = task.get("hardware")
            if not hardware and device != "cpu":
                # Probe outside inference workers once; no device-name assumptions.
                probe = pool.submit(_probe).result(timeout=30)
                hardware = next(x for x in probe["devices"] if x["device"] == device)
            if device != "cpu":
                current = pool.submit(memory_snapshot, device).result(timeout=30)
                ram_key = self.ram_leases.setdefault(lane, secrets.token_hex(16))
                self.host.resident(ram_key, current["pid"], current["rss"])
                reserve = task.get("gpu_reserve_bytes")
                # A new client's probe sees our already-resident models as used
                # memory. Count them once, not both as an external allocation
                # and as this worker's charged residency.
                observed_capacity = min(
                    hardware["total_bytes"],
                    current["free_bytes"] + current.get("device_reserved", 0),
                )
                # An application occupying VRAM at broker startup can finish.
                # Its released capacity must become usable by later requests;
                # retaining the first low reading strands a healthy GPU on CPU.
                # The physical fraction/cap and live-free reserve still apply.
                startup_free = self.startup_free[device] = max(
                    self.startup_free.get(device, 0), observed_capacity
                )
                budget = DeviceBudget.resolve(
                    hardware["total_bytes"],
                    startup_free,
                    task.get("gpu_memory_bytes"),
                    reserve,
                )
                if lanes > 1:
                    # Each lane is admitted against its share of the device;
                    # the host-wide lease below still bounds their sum.
                    budget = DeviceBudget(budget.total_bytes, budget.ceiling_bytes // lanes,
                                          budget.reserve_bytes)
                predicted = int(task.get("device_peak_bytes", 3 * 1024**3))
                estimate = max(0, predicted - current.get("torch_reusable_bytes", 0))
                resident = current.get("device_reserved", 0)
                if resident + estimate > budget.ceiling_bytes and resident:
                    _kill_pool(pool)
                    self.pools[lane] = pool = ProcessPoolExecutor(
                        1, mp_context=mp.get_context("spawn")
                    )
                    self.resident.pop(lane, None)
                    self.host.release(self.device_leases.pop(lane, ""))
                    self.host.release(self.ram_leases.pop(lane, ""))
                    current = pool.submit(memory_snapshot, device).result(timeout=30)
                    resident = current.get("device_reserved", 0)
                    estimate = max(0, predicted - current.get("torch_reusable_bytes", 0))
                if not budget.permits(resident, 0, estimate, current["free_bytes"]):
                    raise MemoryError("insufficient accelerator memory headroom")
                device_key = self.device_leases.setdefault(lane, secrets.token_hex(16))
                physical_id = hardware.get("uuid") or device
                # This ceiling covers every runtime on the physical device.
                # The worker ceiling already subtracts other allocations via
                # startup free memory; subtracting them again here deadlocks
                # otherwise admissible work in a second Python environment.
                host_device_ceiling = min(
                    hardware["total_bytes"] - budget.reserve_bytes,
                    task.get("gpu_memory_bytes") or int(0.8 * hardware["total_bytes"]),
                )
                if not self.host.reserve_device(
                    device_key,
                    current["pid"],
                    physical_id,
                    resident + estimate,
                    host_device_ceiling,
                ):
                    raise MemoryError("accelerator reserved by another runtime; incomplete")
            key, threads = self.acquire(
                run,
                min(4, self.budget.cpus),
                512 * 1024**2,
                os.getpid(),
                power_of_two=True,
                cancellation=cancellation,
            )
            future = pool.submit(
                execute,
                {
                    **task,
                    "threads": threads,
                    "device_limit_bytes": budget.ceiling_bytes if device != "cpu" else None,
                },
            )
            deadline = time.monotonic() + task.get("timeout", 180)
            while True:
                try:
                    result = future.result(timeout=0.2)
                    break
                except TimeoutError:
                    if future.done():
                        raise
                    if not _alive(pid) or cancellation is not None and cancellation.is_set():
                        raise ExecutionCancelled("requester exited during inference; cancelled")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("accelerator task deadline exceeded; incomplete")
            telemetry = result.get("compute", {})
            self.resident[lane] = telemetry
            ram_key = self.ram_leases.setdefault(lane, secrets.token_hex(16))
            self.host.resident(
                ram_key,
                telemetry["pid"],
                telemetry.get("rss", 0)
                + (telemetry.get("device_reserved", 0) if device == "mps" else 0),
            )
            if device != "cpu":
                if not self.host.reserve_device(
                    self.device_leases[lane],
                    telemetry["pid"],
                    physical_id,
                    telemetry.get("device_reserved", 0),
                    host_device_ceiling,
                ):
                    raise MemoryError("actual residency exceeded the device budget; worker reaped")
            self.gpu_peaks[lane] = max(
                self.gpu_peaks.get(lane, 0), telemetry.get("device_reserved", 0)
            )
            result["compute"] = {
                **telemetry,
                "attempt": attempt,
                "queue_and_execution_seconds": time.monotonic() - started,
            }
            self._attempt(attempt, task, pid, "completed")
            return result
        except BaseException as exc:
            # Native failures cannot keep using memory after a lease is released.
            _kill_pool(self.pools.pop(lane, None))
            self.resident.pop(lane, None)
            self.host.release(self.device_leases.pop(lane, ""))
            self.host.release(self.ram_leases.pop(lane, ""))
            self._attempt(
                attempt,
                task,
                pid,
                "cancelled" if isinstance(exc, ExecutionCancelled) else "failed",
                f"{type(exc).__name__}: {exc}",
            )
            raise
        finally:
            if key:
                self.release(key)
            self.last_activity = time.monotonic()

    def status(self):
        with self.condition:
            return dict(
                protocol=PROTOCOL,
                pid=os.getpid(),
                cpu_budget=self.budget.cpus,
                memory_budget_bytes=self.budget.memory_bytes,
                pending=self.pending,
                pending_by_device=dict(self.pending_by_device),
                pending_by_lane=dict(self.pending_by_lane),
                lanes=dict(self.lane_counts),
                pending_bytes=self.pending_bytes,
                host_reservations=self.host.snapshot(),
                leases=len(self.leases),
                resident=dict(self.resident),
                gpu_peaks=dict(self.gpu_peaks),
            )

    def close(self):
        for pool in self.pools.values():
            _kill_pool(pool)
        for key in self.device_leases.values():
            self.host.release(key)
        for key in self.ram_leases.values():
            self.host.release(key)
        for key in self.leases:
            self.host.release(key)
        for dispatcher in self.dispatchers.values():
            dispatcher.shutdown(wait=True, cancel_futures=True)
        self.db.close()


class Manager(BaseManager):
    pass


Manager.register("broker")
_local = threading.local()


@functools.lru_cache(maxsize=8)
def _runtime_versions(executable):
    """Identify the worker environment without initializing an accelerator."""
    from .devices import versions

    if Path(executable).absolute() == Path(sys.executable).absolute():
        return versions()
    try:
        result = subprocess.run(
            [
                executable,
                "-c",
                "import json; from metascience_observatory_image_analysis.compute.devices import versions; print(json.dumps(versions()))",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise BackendUnavailable(f"Cannot identify compute worker runtime: {exc}") from exc


class Client:
    def __init__(self, proxy, run, cpus=None, memory=None):
        from ..image_forensics.image_resources import ResourceBudget

        limits = ResourceBudget.resolve(cpus, memory)
        self.proxy, self.run = proxy, run
        self.proxy.register(run, os.getpid(), limits.cpus, limits.memory_bytes)

    def acquire(self, requested, memory, pid, power_of_two=False):
        return self.proxy.acquire(self.run, requested, memory, pid, power_of_two)

    def release(self, key):
        return self.proxy.release(key)

    def execute(self, task, owner_pid=None):
        return self.proxy.execute(self.run, task, owner_pid or os.getpid())

    def status(self):
        return self.proxy.status()

    def cancel(self, pid=None):
        return self.proxy.cancel(self.run, pid)


def service_key(runtime_python):
    """The broker a client may use. Runtime environments have separate
    workers/endpoints; CPU caps are global within one service.

    THE CODE THE WORKER RUNS IS PART OF THE KEY. The worker imports
    `text_regions` (CraftDetector, CONFIG), the panel detector and the
    document reader from whichever tree STARTED the broker, then files its
    masks under the signature the CLIENT sent. Keyed on the broker's own four
    files only, a client of one tree was served by a broker of another and
    received masks computed by code its signature does not describe (found
    in review, 2026-10-01). `workload_signature` names exactly the files every
    localization signature and qualification key already hash."""
    from .devices import workload_signature

    return digest(
        [
            PROTOCOL,
            # Resolving the symlink would collapse distinct virtual environments
            # onto their shared base binary, mixing incompatible ONNX runtimes.
            str(Path(runtime_python).absolute()),
            _runtime_versions(runtime_python),
            # Device indices belong to the worker's visibility/order namespace.
            # Different namespaces cannot safely share one process even when
            # their Python executable is the same.
            {name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")},
            # The lane count is fixed when a broker starts; a client asking
            # for a different one must get its own broker, not a silent reuse.
            os.environ.get("METASCIENCE_GPU_LANES", ""),
            *(
                Path(__file__).with_name(name).read_text()
                for name in ("broker.py", "worker.py", "leases.py", "dispatch.py")
            ),
            {workload: workload_signature(workload) for workload in WORKER_WORKLOADS},
        ]
    )[:20]


def connect(run=None, cpus=None, memory=None, *, executable=None, refresh=False):
    runtime_python = executable or gpu_python()
    key = service_key(runtime_python)
    if not refresh and getattr(_local, "key", None) == key and run is None:
        try:
            # A long-lived caller can outlive the service's idle grace period.
            # Reattach here instead of misreporting an expired connection as
            # an inference failure and falling back on every subsequent image.
            if _local.client.proxy.ping()["protocol"] == PROTOCOL:
                return _local.client
        except (OSError, EOFError, KeyError):
            pass
        _local.key, _local.client = None, None
    root = cache_root() / ("broker-" + key)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        root.chmod(0o700)
    endpoint = root / "endpoint.json"

    def attach():
        cfg = json.loads(endpoint.read_text())
        manager = Manager(address=("127.0.0.1", cfg["port"]), authkey=bytes.fromhex(cfg["auth"]))
        manager.connect()
        proxy = manager.broker()
        if proxy.ping()["protocol"] != PROTOCOL:
            raise BackendUnavailable("compute broker protocol mismatch")
        return proxy

    with file_lock(root / "startup.lock"):
        try:
            proxy = attach()
        except (OSError, ValueError, EOFError, KeyError):
            log = (root / "broker.log").open("ab")
            subprocess.Popen(
                [runtime_python, "-m", __name__, "--serve", str(root)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=os.name != "nt",
            )
            log.close()
            deadline = time.monotonic() + 30
            while True:
                try:
                    proxy = attach()
                    break
                except (OSError, ValueError, EOFError, KeyError):
                    if time.monotonic() >= deadline:
                        raise BackendUnavailable(
                            f"compute broker failed to start; see {root / 'broker.log'}"
                        )
                    time.sleep(0.1)
    client = Client(proxy, run or f"{os.getpid()}-{secrets.token_hex(8)}", cpus, memory)
    if run is None:
        _local.key, _local.client = key, client
    return client


def serve(root):
    root = Path(root)
    service = Broker(root)

    class ServerManager(BaseManager):
        pass

    ServerManager.register("broker", callable=lambda: service)
    auth = secrets.token_bytes(32)
    server = ServerManager(address=("127.0.0.1", 0), authkey=auth).get_server()
    atomic_write_text(
        root / "endpoint.json", json.dumps({"port": server.address[1], "auth": auth.hex()})
    )
    if os.name != "nt":
        (root / "endpoint.json").chmod(0o600)

    def idle():
        while True:
            time.sleep(5)
            if (
                not service.pending
                and not service.leases
                and time.monotonic() - service.last_activity > 120
            ):
                service.close()
                os._exit(0)

    threading.Thread(target=idle, daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(sys.argv[2])
