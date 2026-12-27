"""Restartable native-code worker; a stuck pair remains unfinished work.

Keep a process alive between pairs so decoded features can be reused. The parent
owns the durable cursor. A timeout or native crash never becomes a negative.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import threading
from concurrent.futures import ThreadPoolExecutor


def _serve(connection, compare):
    try:
        from .within_parallel import _init_limits
        _init_limits()
        if compare is None:
            import cv2
            from .exhaustive_pairs import InventoryMatcher
            cv2.setNumThreads(1)
            # Content references in, per-orientation statistics out: the
            # parent attaches row identity (`exhaustive_pairs.hit_record`).
            compare = InventoryMatcher().compare_content
        connection.send(('ready', None))
        while True:
            request = connection.recv()
            if request is None:
                return
            try:
                value = compare(*request)
            except Exception as exc:
                connection.send(('error', f'{type(exc).__name__}: {exc}'))
            else:
                connection.send(('ok', value))
    except (EOFError, BrokenPipeError):
        # Parent cancellation owns the unfinished comparison and checkpoint.
        return
    except Exception as exc:
        connection.send(('error', f'worker initialization: {type(exc).__name__}: {exc}'))
    finally:
        connection.close()


class ComparisonWorker:
    """One in-flight pair, with a killable deadline and lazy crash recovery."""

    def __init__(self, timeout_s=60, *, compare=None, startup_timeout_s=60):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('Comparison timeout must be finite and positive')
        if not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
            raise ValueError('Startup timeout must be finite and positive')
        self.timeout_s = timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.compare = compare
        self.process = None
        self.connection = None

    def _receive(self, deadline, stage):
        if not self.connection.poll(deadline):
            self.close()
            raise TimeoutError(f'{stage} exceeded {deadline:g}s; comparison unfinished')
        try:
            return self.connection.recv()
        except (EOFError, OSError) as exc:
            process = self.process
            process.join(timeout=0.2)
            code = process.exitcode
            self.close()
            raise RuntimeError(f'{stage} worker exited {code}; comparison unfinished') from exc

    def _start(self):
        context = mp.get_context('spawn')
        parent, child = context.Pipe()
        self.connection = parent
        self.process = context.Process(target=_serve, args=(child, self.compare), daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.close()
            raise
        finally:
            child.close()
        status, value = self._receive(self.startup_timeout_s, 'initialization')
        if status != 'ready':
            self.close()
            raise RuntimeError(value)

    def __call__(self, a, b, *extra):
        if self.process is None:
            self._start()
        try:
            self.connection.send((a, b, *extra))
        except (OSError, EOFError) as exc:
            self.close()
            raise RuntimeError('Comparison worker disconnected; comparison unfinished') from exc
        status, value = self._receive(self.timeout_s, 'pair')
        if status != 'ok':
            raise RuntimeError(value)
        return value

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.pid is None:
                self.process.close()
                self.process = None
                return
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            self.process.close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ComparisonPool:
    """Bounded persistent killable comparators; parent alone commits results."""
    def __init__(self, workers, timeout_s):
        self.workers = workers
        self.timeout_s = timeout_s
        self.executor = ThreadPoolExecutor(workers)
        self.local = threading.local()
        self.instances = []
        self.lock = threading.Lock()

    def _one(self, pair):
        if not hasattr(self.local, 'worker'):
            self.local.worker = ComparisonWorker(self.timeout_s)
            with self.lock:
                self.instances.append(self.local.worker)
        try:
            return self.local.worker(*pair), None
        except Exception as exc:
            return None, f'{type(exc).__name__}: {exc}'

    def map_groups(self, groups):
        """Run each group of pairs IN ORDER on one worker process.

        The cross-paper matcher caches decoded pixels and features per
        process; a group ordered so consecutive pairs share a panel keeps
        that panel hot. Groups are claimed dynamically by the threads, so a
        slow group never idles the others until the batch ends. Returns the
        outcomes of every group, in group order."""
        def run(group):
            return [self._one(pair) for pair in group]
        return list(self.executor.map(run, groups))

    def map(self, pairs):
        for start in range(0, len(pairs), 2*self.workers):
            yield from self.executor.map(self._one, pairs[start:start+2*self.workers])

    def close(self):
        for worker in self.instances:
            worker.close()
        self.executor.shutdown(wait=True, cancel_futures=True)
