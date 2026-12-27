"""Disposable previews; original evidence is always resolved and verified first."""
from .timing import timed
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time

from PIL import Image
from ..atomicio import file_lock

SIZE = (260, 120)
VERSION = 'thumbnail-png-v1'
MAX_BYTES = 1024 ** 3


#: A thumbnail served this long after its last recorded use is touched again,
#: so eviction by modification time is eviction by LAST USE, at one metadata
#: write per file per hour rather than one per request.
TOUCH_SECONDS = 3600
#: A full directory scan happens at most this often unless the running
#: estimate says the cache is over its limit.
SCAN_SECONDS = 600


class Thumbnails:
    def __init__(self, catalog):
        self.catalog = catalog
        self.folder = catalog.path.parent / 'derived' / 'thumbnails'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.estimate = None  # bytes, from the last scan plus what was added since
        self.scanned = 0.0
        self.guard = threading.Lock()

    def target(self, source):
        sha = source.get('sha256')
        if not sha:
            path=Path(source['path']); st=path.stat()
            row=self.catalog.reader.execute('select sha,size,mtime,ctime from files where path=?',[str(path)]).fetchone()
            if not row or tuple(row[1:]) != (st.st_size,st.st_mtime_ns,st.st_ctime_ns):
                self.catalog.register_file(path)
                row=self.catalog.reader.execute('select sha,size,mtime,ctime from files where path=?',[str(path)]).fetchone()
            sha=row[0]
        key=hashlib.sha256(f'{sha}:{SIZE}:{VERSION}'.encode()).hexdigest()
        return self.folder / f'{key}.png'

    def lock(self, target):
        """One of 256 stable lock files, not one per thumbnail.

        A lock file is never unlinked (that splits waiters between inodes), so
        a lock per target left 8,477 `.lock` files beside 8,477 thumbnails."""
        return file_lock(self.folder / '.locks' / f'{target.stem[:2]}.lock')

    def result(self, source, target):
        if target.is_symlink() or not target.resolve().is_relative_to(self.folder.resolve()):
            raise ValueError('Thumbnail escapes local cache')
        return {**source,'path':str(target),'record':{'name':'thumbnail.png'},'thumbnail_ready':True}

    @staticmethod
    def touch(target):
        try:
            if time.time() - target.stat().st_mtime > TOUCH_SECONDS: os.utime(target)
        except OSError:
            pass

    def lookup(self, source):
        target=self.target(source)
        if not target.is_file(): return {**source,'thumbnail_ready':False}
        self.touch(target)
        return self.result(source,target)

    @timed("thumbnail")
    def generate(self, source):
        target=self.target(source)
        added=0
        # The same source shared by several findings/processes is decoded once.
        with self.lock(target):
            if not target.is_file():
                with Image.open(source['path']) as original:
                    image=original.convert('RGBA') if 'A' in original.getbands() else original.convert('RGB')
                    image.thumbnail(SIZE,Image.Resampling.LANCZOS)
                    fd,name=tempfile.mkstemp(dir=self.folder,suffix='.tmp')
                    try:
                        with os.fdopen(fd,'wb') as stream: image.save(stream,format='PNG')
                        if source.get('sha256') and self.catalog.file_for(source['sha256'])!=source['path']:
                            raise ValueError('Source changed while generating thumbnail')
                        os.replace(name,target)
                        added=target.stat().st_size
                    finally:
                        if os.path.exists(name): os.unlink(name)
            else:
                self.touch(target)
        self.evict(target, added)
        return self.result(source,target)

    def evict(self, keep, added=0):
        """Keep the cache under MAX_BYTES, least recently used first.

        Every generated thumbnail used to glob and stat the whole folder (45 ms
        at 8,477 files). The size is now a running estimate, and the folder is
        scanned only when the estimate passes the limit or SCAN_SECONDS have
        gone by. Eviction is local derived media only; evidence never enters it.
        """
        with self.guard:
            if self.estimate is not None: self.estimate += added
            due = self.estimate is None or self.estimate > MAX_BYTES or time.monotonic() - self.scanned > SCAN_SECONDS
            if not due: return
            self.scanned = time.monotonic()
        with file_lock(self.folder / '.eviction.lock'):
            files=[]; stale_locks=[]
            with os.scandir(self.folder) as entries:
                for entry in entries:
                    try:
                        if entry.name.endswith('.png') and entry.is_file():
                            st=entry.stat(); files.append((st.st_mtime_ns,Path(entry.path),st.st_size))
                        elif entry.name.endswith('.lock') and entry.name != '.eviction.lock' and entry.is_file():
                            # Per-thumbnail locks from before the striped locks;
                            # an hour unused is long past any waiter.
                            if time.time() - entry.stat().st_mtime > 3600: stale_locks.append(Path(entry.path))
                    except OSError:
                        continue
            for path in stale_locks: path.unlink(missing_ok=True)
            files.sort(key=lambda r:r[0])
            total=sum(size for _,_,size in files)
            for _,path,size in files:
                if total<=MAX_BYTES: break
                if path!=keep: path.unlink(missing_ok=True);total-=size
        with self.guard: self.estimate = total
