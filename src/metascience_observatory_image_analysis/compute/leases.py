"""Transactional physical-host reservations across incompatible worker runtimes."""

import contextlib
import sqlite3
import time

import psutil

from .devices import cache_root


class HostLeases:
    def __init__(self, path=None):
        self.path = path or cache_root() / "host-leases.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS leases (id TEXT PRIMARY KEY, pid INTEGER, born REAL, kind TEXT, device TEXT, cpus INTEGER, bytes INTEGER, updated REAL)"
            )

    @contextlib.contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _reap(db):
        for key, pid, born in db.execute("SELECT id,pid,born FROM leases").fetchall():
            try:
                alive = abs(psutil.Process(pid).create_time() - born) < 0.01
            except psutil.Error:
                alive = False
            if not alive:
                db.execute("DELETE FROM leases WHERE id=?", (key,))

    def acquire_cpu(self, key, pid, requested, per_worker, cpus, memory):
        with self.transaction() as db:
            self._reap(db)
            used_cpu, reserved_ram = db.execute(
                "SELECT COALESCE(SUM(cpus),0),COALESCE(SUM(bytes),0) FROM leases WHERE kind='cpu'"
            ).fetchone()
            used_ram = reserved_ram + self._resident_bytes(db)
            count = min(requested, max(0, cpus - used_cpu), max(0, memory - used_ram) // per_worker)
            if count:
                self._put(db, key, pid, "cpu", "", count, count * per_worker)
            return count

    @staticmethod
    def _resident_bytes(db):
        # Several consumers can retain models in one process. Their records
        # measure its whole RSS, so adding them would charge those pages twice.
        return sum(
            row[0]
            for row in db.execute(
                "SELECT MAX(bytes) FROM leases WHERE kind='resident' GROUP BY pid"
            )
        )

    def resident_bytes(self):
        with self.transaction() as db:
            self._reap(db)
            return self._resident_bytes(db)

    def resident(self, key, pid, amount):
        """Charge actual resident RAM even when an underestimated allocation grew.

        This does not grant admission: the next request sees the full charge.
        Unified-memory worker RSS and device memory are conservatively summed.
        """
        with self.transaction() as db:
            self._reap(db)
            self._put(db, key, pid, "resident", "", 0, amount)

    def snapshot(self):
        with self.transaction() as db:
            self._reap(db)
            return [
                dict(zip(("kind", "device", "cpus", "bytes"), row))
                for row in db.execute("SELECT kind,device,cpus,bytes FROM leases")
            ]

    def reserve_device(self, key, pid, device, amount, ceiling):
        with self.transaction() as db:
            self._reap(db)
            occupied = db.execute(
                "SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='device' AND device=? AND id<>?",
                (device, key),
            ).fetchone()[0]
            if occupied + amount > ceiling:
                return False
            self._put(db, key, pid, "device", device, 0, amount)
            return True

    @staticmethod
    def _put(db, key, pid, kind, device, cpus, amount):
        db.execute(
            "INSERT OR REPLACE INTO leases VALUES(?,?,?,?,?,?,?,?)",
            (key, pid, psutil.Process(pid).create_time(), kind, device, cpus, amount, time.time()),
        )

    def release(self, key):
        with self.transaction() as db:
            db.execute("DELETE FROM leases WHERE id=?", (key,))
