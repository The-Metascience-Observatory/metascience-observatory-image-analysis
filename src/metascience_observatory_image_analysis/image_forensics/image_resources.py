"""Run-scoped CPU/memory admission and persistent localization workers.

The coordinator's authenticated loopback endpoint is inherited by image children.
Only artifact paths cross IPC. Models are never loaded into matching workers.
"""
from __future__ import annotations

import contextlib
import json
import math
import multiprocessing as mp
import os
import secrets
import socket
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.managers import BaseManager, Server
from pathlib import Path


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def cpu_capacity():
    try:
        cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu = os.cpu_count() or 1
    quota = _read('/sys/fs/cgroup/cpu.max').split()
    if len(quota) == 2 and quota[0] != 'max':
        cpu = min(cpu, max(1., int(quota[0])/int(quota[1])))
    else:
        quota = _read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
        period = _read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
        if quota.isdigit() and period.isdigit() and int(period) > 0:
            cpu = min(cpu, max(1., int(quota)/int(period)))
    return cpu


def memory_available():
    try:
        import psutil
        memory = psutil.virtual_memory().available
    except ImportError as exc:
        raise RuntimeError('Memory availability cannot be measured; install psutil') from exc
    limit, used = _read('/sys/fs/cgroup/memory.max'), _read('/sys/fs/cgroup/memory.current')
    if not limit:
        limit = _read('/sys/fs/cgroup/memory/memory.limit_in_bytes')
        used = _read('/sys/fs/cgroup/memory/memory.usage_in_bytes')
    if limit.isdigit() and used.isdigit():
        memory = min(memory, max(0, int(limit)-int(used)))
    return memory


@dataclass(frozen=True)
class ResourceBudget:
    cpus: int
    memory_bytes: int

    @classmethod
    def host(cls):
        from ..compute.leases import HostLeases
        # OS available memory already excludes our resident models. Restore
        # that population before calculating an aggregate host ceiling; the
        # shared ledger subtracts the residents once during admission.
        owned = HostLeases().resident_bytes()
        return cls(max(1, math.floor(.9*cpu_capacity())), int(.75*(memory_available()+owned)))

    @classmethod
    def resolve(cls, cpus=None, memory_bytes=None):
        capacity = cpu_capacity()
        cpus = cpus or int(os.environ.get('METASCIENCE_IMAGE_CPU_BUDGET', '0'))
        memory_bytes = memory_bytes or int(os.environ.get('METASCIENCE_IMAGE_MEMORY_BYTES', '0'))
        if cpus < 0 or memory_bytes < 0:
            raise ValueError('Resource budgets must be positive or zero for automatic')
        available_memory = memory_available()
        return cls(min(math.floor(capacity), cpus or max(1, math.floor(.9*capacity))),
                   min(available_memory, memory_bytes or int(.75*available_memory)))


#: A requester that asked for slots this recently still counts as active when
#: dividing the budget, so a paper between two stages (harvest, rendering, a
#: GPU wait) keeps its share for a moment instead of watching another paper
#: take every core for a multi-minute stage.
FAIR_SHARE_WINDOW_S = 20.0

#: Admission gives up after this long unless another live requester -- in
#: this run or another run sharing the host -- holds slots it will release (a
#: stage finishing is progress, not a deadlock). A requester that already holds
#: slots keeps the fixed deadline, so two papers each holding some and wanting
#: more cannot wait on each other forever. MEASURED 2026-09-26: with two author
#: runs sharing the GPU broker, a paper blocked only by the OTHER run's slots
#: still hit the 120 s deadline and crashed; it now waits.
ADMISSION_DEADLINE_S = 120.0


class FairShare:
    """Divide a CPU budget between concurrent requesters (paper processes).

    Stages hold their slots for the whole stage, so admission is where fairness
    has to happen: a requester may hold at most `budget // active` slots, where
    `active` counts requesters holding slots, waiting, or seen within
    `FAIR_SHARE_WINDOW_S`. Alone, a requester may use the whole budget. This
    replaces the sweep's static `cpus // paper_jobs` split, which left a large
    paper's clone stage on one core while small papers finished.
    """

    def __init__(self, window: float = FAIR_SHARE_WINDOW_S):
        self.window = window
        self.seen: dict[int, float] = {}
        self.waiting: dict[int, int] = {}

    def enter(self, pid: int) -> None:
        self.seen[pid] = time.monotonic()
        self.waiting[pid] = self.waiting.get(pid, 0) + 1

    def leave(self, pid: int) -> None:
        self.seen[pid] = time.monotonic()
        n = self.waiting.get(pid, 0) - 1
        if n > 0:
            self.waiting[pid] = n
        else:
            self.waiting.pop(pid, None)

    def allowance(self, pid: int, budget: int, held: dict[int, int], alive) -> int:
        """Slots `pid` may still take; `held` maps pid -> slots held now."""
        now = time.monotonic()
        for other, at in list(self.seen.items()):
            if other == pid or other in held or self.waiting.get(other):
                continue
            if now - at > self.window or not alive(other):
                self.seen.pop(other, None)
        active = {pid} | {p for p, n in held.items() if n} | set(self.waiting) | set(self.seen)
        active = {p for p in active if p == pid or alive(p)}
        share = max(1, budget // len(active))
        return max(0, share - held.get(pid, 0))


def _held_by_pid(leases) -> dict[int, int]:
    held: dict[int, int] = {}
    for row in leases:
        held[row['pid']] = held.get(row['pid'], 0) + row['cpus']
    return held


def _host_cpu_held_by_others(host, pid: int) -> bool:
    """Do live processes other than `pid` hold host CPU leases (any run)?

    Raises when the ledger cannot be read. The caller decides what an unread
    ledger means and records it: "unknown" is not "nobody holds slots".
    """
    with host.transaction() as db:
        host._reap(db)
        row = db.execute("SELECT COUNT(*) FROM leases WHERE kind='cpu' AND pid != ? AND cpus > 0",
                         (pid,)).fetchone()
    return bool(row and row[0])


def _pid_alive(pid: int) -> bool:
    import psutil
    return psutil.pid_exists(pid)


#: Per-paper telemetry rows kept for exited papers, newest first. A sweep of
#: thousands of papers must not grow the coordinator without bound.
PAPER_TELEMETRY_RETAINED = 512

PAPER_SCOPE_NOTE = ('This paper only: its own process tree (the direct child of the run '
                    'coordinator that this request came from, and every descendant), sampled '
                    'once a second from the moment the coordinator first saw it; admissions '
                    'and waits are this paper\'s requests only.')
RUN_SCOPE_NOTE = ('The WHOLE run coordinator since it started -- every paper of a sweep, '
                  'plus shared OCR workers. Not a per-paper figure: a 25 s paper inside a '
                  'sweep read 17 GB here before 2026-10-01 because these counters were '
                  'reported as if they were its own.')


def _paper_root(pid: int, owner: int) -> int:
    """The coordinator's direct child that `pid` descends from.

    A paper is one child process of the run coordinator; its stages may ask
    for slots from grandchildren (worker pools). `pid` itself when it is the
    owner, or when the ancestry cannot be read -- never a different paper.
    """
    if pid == owner:
        return pid
    try:
        import psutil
        process = psutil.Process(pid)
        for parent in process.parents():
            if parent.pid == owner:
                return process.pid
            process = parent
    except Exception:  # noqa: BLE001 -- telemetry must never fail admission
        return pid
    return pid


def _localize(task):
    import numpy as np
    from .text_regions import PreparedImage, TextRegionStore
    from .within_parallel import _init_limits
    global _store
    path, threads = task
    if '_store' not in globals():
        _init_limits()
        # Loading the model is deferred until a cache miss.
        _store = TextRegionStore()
    if _store.detector is None:
        # TextRegionStore invokes this lazily after checking its disk cache.
        def detect(pixels):
            from .text_regions import CraftDetector
            _store.detector = CraftDetector(threads)
            return _store.detector(pixels)
        _store.detector = detect
    import torch
    torch.set_num_threads(threads)
    pixels = np.load(path, mmap_mode='r', allow_pickle=False)
    return _store.localize(PreparedImage.from_bgr(pixels))


class Coordinator:
    def __init__(self, budget):
        self.shared = None
        self.shared_lock = threading.Lock()
        if os.environ.get('METASCIENCE_COMPUTE_WORKER') != '1':
            from ..compute.devices import resolve
            if resolve('craft').device != 'cpu':
                from ..compute.broker import connect
                self.shared = connect(f'run-{os.getpid()}-{secrets.token_hex(8)}', budget.cpus, budget.memory_bytes)
        self.owner_pid = os.getpid()
        self.budget = budget
        self.fair = FairShare()
        self.condition = threading.Condition()
        self.leases = {}
        from ..compute.leases import HostLeases
        self.host = HostLeases()
        self.host_budget = ResourceBudget.host()
        from .resource_calibration import selected_threads
        self.threads, self.calibration = selected_threads(budget.cpus, budget.memory_bytes)
        self.ocr_workers = max(1, min(budget.cpus//self.threads, budget.memory_bytes//(2*1024**3)))
        self.ocr_slots = threading.BoundedSemaphore(self.ocr_workers)
        self.resident_keys = set()
        self.pool = None
        self.pool_lock = threading.Lock()
        # Linux parent-death signals track the spawning thread. RPC request
        # threads end between papers, so only this persistent thread may spawn.
        self.dispatcher = ThreadPoolExecutor(1, thread_name_prefix='image-ocr-owner')
        self.peak_resident_bytes = 0
        self.admissions = 0
        self.wait_seconds = 0.
        self.failures = 0
        # Host-ledger reads that failed while deciding whether to keep waiting.
        # Such a read falls back to the fixed deadline; a later timeout names it.
        self.ledger_read_failures = 0
        self.ledger_read_error = None
        self.peak_process_rss = 0
        self.memory_samples = 0
        self.started_at = time.time()
        # Per-paper telemetry, keyed by the coordinator's direct child pid
        # (`_paper_root`). The run counters above cover every paper at once.
        self.papers = {}
        self.papers_lock = threading.Lock()
        self._sample_stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample_memory, daemon=True,
                                         name='image-memory-sampler')
        self._sampler.start()

    def _sample_memory(self):
        import psutil
        while not self._sample_stop.is_set():
            try:
                root = psutil.Process(self.owner_pid)
                processes = [root, *root.children(recursive=True)]
                total = 0
                rss = {}
                for process in processes:
                    try:
                        rss[process.pid] = process.memory_info().rss
                        total += rss[process.pid]
                    except psutil.Error:
                        continue
                self.peak_process_rss = max(self.peak_process_rss, total)
                self.memory_samples += 1
                self._sample_papers(root, rss)
                self.resident_bytes()
            except psutil.Error:
                pass
            self._sample_stop.wait(1.)

    def _paper_row(self, pid):
        """The telemetry row for one paper; caller holds `papers_lock`."""
        row = self.papers.get(pid)
        if row is None:
            row = self.papers[pid] = dict(first_seen_at=time.time(), last_seen_at=time.time(),
                                          admissions=0, admission_wait_seconds=0.,
                                          peak_process_tree_rss_bytes=0, memory_samples=0)
            if len(self.papers) > PAPER_TELEMETRY_RETAINED:
                stale = sorted(self.papers, key=lambda k: self.papers[k]['last_seen_at'])
                for key in stale[:len(self.papers) - PAPER_TELEMETRY_RETAINED]:
                    if key != pid:
                        self.papers.pop(key, None)
        return row

    def _sample_papers(self, root, rss):
        """Peak RSS of each direct child's own tree: one paper per child."""
        import psutil
        for child in root.children(recursive=False):
            try:
                tree = [child.pid, *(p.pid for p in child.children(recursive=True))]
            except psutil.Error:
                continue
            total = sum(rss.get(pid, 0) for pid in tree)
            with self.papers_lock:
                row = self._paper_row(child.pid)
                row['peak_process_tree_rss_bytes'] = max(row['peak_process_tree_rss_bytes'], total)
                row['memory_samples'] += 1
                row['last_seen_at'] = time.time()

    def _note_admission(self, pid, waited):
        paper = _paper_root(pid, self.owner_pid)
        with self.papers_lock:
            row = self._paper_row(paper)
            row['admissions'] += 1
            row['admission_wait_seconds'] += waited
            row['last_seen_at'] = time.time()

    def resident_bytes(self):
        try:
            import psutil
        except ImportError:
            return 0
        processes = list((self.pool._processes or {}).values()) if self.pool else []
        total = 0
        for process in processes:
            try:
                if process.is_alive():
                    resident = psutil.Process(process.pid).memory_info().rss
                    total += resident
                    key = f'cpu-ocr-{self.owner_pid}-{process.pid}'
                    self.host.resident(key, process.pid, resident)
                    self.resident_keys.add(key)
            except (OSError, psutil.Error):
                # A worker can exit between is_alive and the RSS read.
                continue
        self.peak_resident_bytes = max(self.peak_resident_bytes, total)
        return total

    def _shared_client(self):
        """A paper's rendering can outlive the broker's idle grace period."""
        if self.shared is None:
            return None
        with self.shared_lock:
            try:
                self.shared.proxy.ping()
            except (OSError, EOFError):
                from ..compute.broker import connect
                self.shared = connect(self.shared.run, self.budget.cpus,
                                      self.budget.memory_bytes, refresh=True)
            return self.shared

    def acquire(self, requested, bytes_per_worker, pid, power_of_two=False):
        if self.shared is not None:
            return self._shared_client().acquire(requested, bytes_per_worker, pid, power_of_two)
        if requested < 1 or bytes_per_worker < 1:
            raise ValueError('Resource requests need positive CPU and memory amounts')
        started = time.monotonic()
        deadline = started + ADMISSION_DEADLINE_S
        with self.condition:
            self.fair.enter(pid)
            try:
                return self._acquire_locked(requested, bytes_per_worker, pid, power_of_two,
                                            started, deadline)
            finally:
                self.fair.leave(pid)
                self.condition.notify_all()

    def _acquire_locked(self, requested, bytes_per_worker, pid, power_of_two, started, deadline):
        while True:
            # A terminated paper must not hold the entire run indefinitely.
            for key, row in list(self.leases.items()):
                if not _pid_alive(row['pid']):
                    self.leases.pop(key)
            free = self.budget.cpus-sum(r['cpus'] for r in self.leases.values())
            memory = min(self.budget.memory_bytes-self.resident_bytes()-sum(r['bytes'] for r in self.leases.values()),
                         int(.75*memory_available()))
            held = _held_by_pid(self.leases.values())
            allowance = self.fair.allowance(pid, self.budget.cpus, held, _pid_alive)
            count = min(requested, free, allowance, memory//max(1, bytes_per_worker))
            if count > 0 and power_of_two:
                count = max(n for n in (1,2,4) if n <= count)
            if count > 0:
                key = secrets.token_hex(12)
                admitted = self.host.acquire_cpu(key, pid, count, bytes_per_worker,
                                                 self.host_budget.cpus, self.host_budget.memory_bytes)
                if admitted and power_of_two:
                    rounded = max(n for n in (1,2,4) if n <= admitted)
                    if rounded != admitted:
                        self.host.release(key)
                        admitted = self.host.acquire_cpu(key, pid, rounded, bytes_per_worker,
                                                         self.host_budget.cpus, self.host_budget.memory_bytes)
                if admitted:
                    self.admissions += 1
                    self.wait_seconds += time.monotonic()-started
                    self._note_admission(pid, time.monotonic()-started)
                    self.leases[key] = dict(cpus=admitted, bytes=admitted*bytes_per_worker, pid=pid)
                    return key, admitted
            if bytes_per_worker > self.budget.memory_bytes:
                raise MemoryError('Task exceeds image memory budget; stage incomplete')
            if not held.get(pid) and (any(p != pid for p, n in held.items() if n)
                                      or self._host_busy(pid)):
                # Waiting behind another live paper's stage -- in this run or
                # another run on the host -- is progress.
                deadline = time.monotonic() + ADMISSION_DEADLINE_S
            if time.monotonic() > deadline:
                unread = (f'; host lease ledger unreadable ({self.ledger_read_failures} reads, last: '
                          f'{self.ledger_read_error}), so waiting behind other runs was not established'
                          if self.ledger_read_error else '')
                raise TimeoutError('Image resource admission exceeded 120s under memory/CPU pressure; '
                                   f'stage incomplete{unread}')
            self.condition.wait(.5)

    def _host_busy(self, pid):
        """Another run's live CPU leases, or False -- counted -- if unreadable.

        A ledger read never decides a crash: an unreadable ledger keeps the
        fixed deadline rather than waiting forever, and the failure is kept so
        the timeout it may cause says why.
        """
        try:
            return _host_cpu_held_by_others(self.host, pid)
        except Exception as exc:  # noqa: BLE001
            self.ledger_read_failures += 1
            self.ledger_read_error = f'{type(exc).__name__}: {exc}'
            return False

    def release(self, key):
        if self.shared is not None:
            return self._shared_client().release(key)
        with self.condition:
            self.leases.pop(key, None)
            self.host.release(key)
            self.condition.notify_all()

    def _submit(self, path, count):
        with self.pool_lock:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(self.ocr_workers, mp_context=mp.get_context('spawn'))
            return self.pool.submit(_localize, (path, count))

    def localize(self, path, pid):
        from ..compute.devices import resolve
        execution = resolve('craft')
        if execution.device != 'cpu':
            from ..compute.execution import run
            from .text_regions import signature, TextRegionStore
            engine = signature(execution)
            result = run('craft', {'path': str(path), 'signature': engine,
                                  'cache_root': str(TextRegionStore(engine_signature=engine).root)},
                         execution=execution, client=self._shared_client(), owner_pid=pid)
            return result['record'], {**result['timing'], 'compute': result['compute']}
        # The model process belongs to this coordinator, not the requesting
        # paper. A dead requester must not release slots while native inference
        # is still using them. The bounded future/worker teardown owns release.
        # Reserve an actual model-worker slot before CPU admission. Otherwise
        # queued OCR requests can hold every host CPU while only a few run.
        if not self.ocr_slots.acquire(timeout=120):
            raise TimeoutError('OCR worker admission exceeded 120s; stage incomplete')
        key = None
        try:
            key, count = self.acquire(self.threads, 512*1024**2, os.getpid(), power_of_two=True)
            try:
                future = self.dispatcher.submit(self._submit, path, count).result(timeout=30)
                return future.result(timeout=180)
            except (TimeoutError, BrokenProcessPool):
                self.failures += 1
                # Native inference must stop before its slots can be reused.
                with self.pool_lock:
                    self._close_pool()
                    self.pool = None
                raise
        finally:
            if key:
                self.release(key)
            self.ocr_slots.release()

    def describe(self, pid=None):
        """Configuration, plus usage counters under an EXPLICIT scope.

        `run` is the coordinator's lifetime -- in a sweep, every paper at
        once. `paper` is the requesting paper's own process tree, or None when
        the caller did not identify itself (an in-process coordinator, where
        the run IS the process). A remote caller is identified automatically
        by `client()`; nothing usage-shaped sits at the top level any more,
        so a run total cannot be read as a paper's.
        """
        paper = None
        if pid is not None and pid != self.owner_pid:
            root = _paper_root(int(pid), self.owner_pid)
            with self.papers_lock:
                row = dict(self.papers.get(root) or {})
            paper = dict(scope='paper', scope_note=PAPER_SCOPE_NOTE, process_pid=root,
                         requesting_pid=int(pid),
                         admissions=row.get('admissions', 0),
                         admission_wait_seconds=row.get('admission_wait_seconds', 0.),
                         peak_process_tree_rss_bytes=row.get('peak_process_tree_rss_bytes'),
                         memory_samples=row.get('memory_samples', 0),
                         first_seen_at=row.get('first_seen_at'),
                         measured=bool(row.get('memory_samples')))
        return dict(shared_compute=self._shared_client().status() if self.shared else None,
                    cpu_budget=self.budget.cpus, memory_budget_bytes=self.budget.memory_bytes,
                    ocr_workers=self.ocr_workers, ocr_threads=self.threads,
                    calibration=self.calibration,
                    worker_failures=self.failures,
                    ledger_read_failures=self.ledger_read_failures,
                    usage_scope='paper' if paper else 'run',
                    paper=paper,
                    run=dict(scope='run', scope_note=RUN_SCOPE_NOTE,
                             coordinator_started_at=self.started_at,
                             coordinator_uptime_seconds=round(time.time() - self.started_at, 3),
                             admissions=self.admissions, admission_wait_seconds=self.wait_seconds,
                             ocr_resident_bytes=self.resident_bytes(),
                             peak_ocr_resident_bytes=self.peak_resident_bytes,
                             peak_process_tree_rss_bytes=self.peak_process_rss,
                             memory_samples=self.memory_samples),
                    memory_measurement='One-second sampled RSS sum of a process tree; shared pages may be counted more than once')

    def close(self):
        self._sample_stop.set()
        self._sampler.join(timeout=2)
        self._close_pool()

    def cancel(self, pid=None):
        """Cancel the caller's own pending model requests, never the run's:
        the run is shared by every paper of a sweep (see `Broker.cancel`)."""
        if self.shared is not None:
            self._shared_client().cancel(pid or os.getpid())
        else:
            with self.pool_lock:
                self._close_pool()
                self.pool = None

    def _close_pool(self):
        """Reset failed inference workers without stopping run-level telemetry."""
        if self.pool:
            processes = list((self.pool._processes or {}).values())
            for process in processes:
                process.terminate()
            for process in processes:
                process.join(timeout=.5)
                if process.is_alive():
                    process.kill()
            self.pool.shutdown(wait=True, cancel_futures=True)
        for key in list(self.resident_keys):
            self.host.release(key)
            self.resident_keys.discard(key)


class _ClientManager(BaseManager):
    pass


class _RunServer(Server):
    """A manager `Server` run on a thread of the caller's own process.

    CPython's `Server.serve_forever` is written for a dedicated manager
    process: its `finally` resets `sys.stdout`/`sys.stderr` to
    `sys.__stdout__`/`sys.__stderr__`. Here that ran in the PARENT, so the end
    of every batch silently discarded the caller's redirection (pytest and
    CliRunner capture, `redirect_stdout`, Rich Live's proxy); measured
    2026-10-18 on the toolkit's `test_batch_cli.py`, whose usage table went
    to the real terminal. `serve_forever` below is the same loop without the
    reset. Saving and restoring the streams instead would still undo a
    redirection installed after the server started.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The stdlib creates this inside `serve_forever`, on the server
        # thread; a stop requested before that thread runs would find none.
        self.stop_event = threading.Event()

    def accepter(self):
        self.listener._listener._socket.settimeout(.2)
        while not self.stop_event.is_set():
            try:
                connection = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self.handle_request, args=(connection,), daemon=True).start()

    def serve_forever(self):
        mp.current_process()._manager_server = self
        try:
            threading.Thread(target=self.accepter, daemon=True).start()
            self.stop_event.wait()
        finally:
            self.listener.close()


_ClientManager.register('coordinator')


class _PaperScopedClient:
    """A remote coordinator proxy that says which paper is asking.

    The coordinator lives in the run's parent; `describe()` through a bare
    proxy cannot know the caller, so it used to answer with run totals that
    each paper then recorded as its own. Everything else passes through.
    """

    def __init__(self, proxy):
        self._proxy = proxy

    def __getattr__(self, name):
        return getattr(self._proxy, name)

    def describe(self):
        return self._proxy.describe(os.getpid())

    def cancel(self):
        return self._proxy.cancel(os.getpid())
_lock = threading.RLock()
_active = None
_references = 0
_remote_client = threading.local()


def client():
    if _active is not None and _active[0].owner_pid == os.getpid():
        return _active[0]
    value = os.environ.get('METASCIENCE_IMAGE_COORDINATOR')
    if not value:
        return None
    if getattr(_remote_client, 'key', None) == value:
        return _remote_client.proxy
    config = json.loads(value)
    manager = _ClientManager(address=('127.0.0.1', config['port']), authkey=bytes.fromhex(config['auth']))
    manager.connect()
    proxy = _PaperScopedClient(manager.coordinator())
    _remote_client.key, _remote_client.proxy = value, proxy
    return proxy


@contextlib.contextmanager
def execution_resources(cpus=None, memory_bytes=None):
    global _active, _references
    with _lock:
        if _active is None and os.environ.get('METASCIENCE_IMAGE_COORDINATOR'):
            inherited = True
        else:
            inherited = False
            if _active is None:
                coordinator = Coordinator(ResourceBudget.resolve(cpus, memory_bytes))
                class ServerManager(BaseManager):
                    pass
                ServerManager.register('coordinator', callable=lambda: coordinator)
                auth = secrets.token_bytes(32)
                server = _RunServer(ServerManager._registry, ('127.0.0.1', 0), auth, 'pickle')
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                os.environ['METASCIENCE_IMAGE_COORDINATOR'] = json.dumps(dict(port=server.address[1], auth=auth.hex()))
                _active = coordinator, server, thread
            _references += 1
    try:
        yield client()
    finally:
        if not inherited:
            with _lock:
                _references -= 1
                if not _references:
                    coordinator, server, thread = _active
                    coordinator.close()
                    coordinator.dispatcher.shutdown(wait=True, cancel_futures=True)
                    server.stop_event.set()
                    thread.join(timeout=2)
                    os.environ.pop('METASCIENCE_IMAGE_COORDINATOR', None)
                    _active = None


@contextlib.contextmanager
def stage_slots(requested, bytes_per_worker):
    coordinator = client()
    if coordinator is None:
        budget = ResourceBudget.resolve()
        if budget.memory_bytes < bytes_per_worker:
            raise MemoryError('Task exceeds image memory budget; stage incomplete')
        from ..compute.leases import HostLeases
        host, limits = HostLeases(), ResourceBudget.host()
        key, deadline = secrets.token_hex(16), time.monotonic()+120
        while True:
            count = host.acquire_cpu(key, os.getpid(), min(requested,budget.cpus),
                                     bytes_per_worker,limits.cpus,limits.memory_bytes)
            if count:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Host CPU/memory admission timed out; stage incomplete')
            time.sleep(.1)
        try:
            yield count
        finally:
            host.release(key)
        return
    key, count = coordinator.acquire(requested, bytes_per_worker, os.getpid())
    try:
        yield count
    finally:
        coordinator.release(key)


@contextlib.contextmanager
def localization_executor(coordinator, workers):
    executor = ThreadPoolExecutor(workers)
    try:
        yield executor
    except BaseException:
        coordinator.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def managed_run(function):
    """Keep one model pool alive across synchronous or async paper orchestration."""
    import functools
    import inspect
    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def asynchronous(*args, **kwargs):
            with execution_resources():
                return await function(*args, **kwargs)
        return asynchronous
    @functools.wraps(function)
    def synchronous(*args, **kwargs):
        with execution_resources():
            return function(*args, **kwargs)
    return synchronous


def scheduled(bytes_per_worker):
    import functools
    import inspect
    def decorate(function):
        if inspect.isgeneratorfunction(function):
            @functools.wraps(function)
            def generator(*args, **kwargs):
                with stage_slots(kwargs['workers'], bytes_per_worker) as count:
                    yield from function(*args, **{**kwargs, 'workers': count})
            return generator
        @functools.wraps(function)
        def call(*args, **kwargs):
            with stage_slots(kwargs['workers'], bytes_per_worker) as count:
                return function(*args, **{**kwargs, 'workers': count})
        return call
    return decorate
