"""Persistent, fair per-device dispatch; a bulk run cannot own the whole queue."""

from collections import OrderedDict, deque
from concurrent.futures import Future
import threading


class FairDispatcher:
    def __init__(self, combine=None):
        self.combine = combine
        self.queues = OrderedDict()
        self.condition = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self._loop, name="compute-device", daemon=True)
        self.thread.start()

    def submit(self, run, function, *args, batch_key=None, batch_limit=1, batch_sizes=None):
        sizes = tuple(batch_sizes or (n for n in (1, 2, 4, 8, 16, 32) if n <= batch_limit))
        if not sizes or sizes[0] != 1 or any(n not in (1, 2, 4, 8, 16, 32) for n in sizes):
            raise ValueError("Batch sizes must include one and qualified powers of two")
        future = Future()
        with self.condition:
            if self.closed:
                raise RuntimeError("Compute dispatcher closed")
            self.queues.setdefault(run, deque()).append(
                (future, function, args, batch_key, min(batch_limit, max(sizes)), sizes)
            )
            self.condition.notify()
        return future

    def _loop(self):
        while True:
            with self.condition:
                while not self.queues and not self.closed:
                    self.condition.wait()
                if not self.queues:
                    return
                run, queue = self.queues.popitem(last=False)
                job = queue.popleft()
                if queue:
                    self.queues[run] = queue
                jobs = [job]
                if self.combine and job[3] is not None and job[4] > 1:
                    # A bounded formation delay also works for a single paper.
                    self.condition.wait(0.01)
                    queue = self.queues.get(run)
                    while queue and len(jobs) < job[4] and queue[0][3:] == job[3:]:
                        jobs.append(queue.popleft())
                    count = max(n for n in job[5] if n <= len(jobs))
                    if len(jobs) > count:
                        queue = self.queues.setdefault(run, deque())
                        for extra in reversed(jobs[count:]):
                            queue.appendleft(extra)
                        jobs = jobs[:count]
                    if queue is not None and not queue:
                        self.queues.pop(run, None)
            jobs = [j for j in jobs if j[0].set_running_or_notify_cancel()]
            if jobs:
                try:
                    values = []
                    remaining = list(jobs)
                    while remaining:
                        count = max(n for n in job[5] if n <= len(remaining))
                        group, remaining = remaining[:count], remaining[count:]
                        values.extend(
                            self.combine([j[2] for j in group])
                            if count > 1
                            else [group[0][1](*group[0][2])]
                        )
                    if len(values) != len(jobs):
                        raise RuntimeError("Batch results do not cover every admitted task")
                    for j, value in zip(jobs, values):
                        j[0].set_result(value)
                except BaseException as exc:
                    for j in jobs:
                        j[0].set_exception(exc)

    def shutdown(self, wait=True, cancel_futures=False):
        with self.condition:
            self.closed = True
            if cancel_futures:
                for queue in self.queues.values():
                    for future, *_ in queue:
                        future.cancel()
                self.queues.clear()
            self.condition.notify_all()
        if wait:
            self.thread.join()
