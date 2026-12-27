"""Byte-bounded process-local scientific array caches; eviction changes no result."""
from collections import OrderedDict
from functools import wraps
from threading import RLock


def array_bytes(value):
    """Count array storage conservatively, including tuple/dict feature bundles."""
    if hasattr(value, 'nbytes'):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(array_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(array_bytes(v) for v in value)
    return 0


def byte_cache(max_bytes=None, max_entries=32):
    def decorate(function):
        items, lock = OrderedDict(), RLock()
        used = 0
        ceiling = max_bytes
        @wraps(function)
        def wrapped(*args, **kwargs):
            nonlocal used, ceiling
            key = (args, tuple(sorted(kwargs.items())))
            with lock:
                if ceiling is None:
                    from .image_resources import ResourceBudget
                    budget = ResourceBudget.resolve()
                    # At most two such caches per matcher. Leave most of each
                    # worker's admission for live descriptors and OpenCV scratch.
                    ceiling = min(64*1024**2, max(0, budget.memory_bytes//budget.cpus//8))
                if key in items:
                    value, size = items.pop(key)
                    items[key] = value, size
                    return value
            value = function(*args, **kwargs)
            size = array_bytes(value)
            with lock:
                if key in items:
                    _, previous = items.pop(key)
                    used -= previous
                if size <= ceiling:
                    while items and (used+size > ceiling or len(items) >= max_entries):
                        _, (_, removed) = items.popitem(last=False)
                        used -= removed
                    items[key] = value, size
                    used += size
            return value
        def clear():
            nonlocal used
            with lock:
                items.clear()
                used = 0
        def info():
            with lock:
                return dict(bytes=used, entries=len(items), max_bytes=ceiling)
        wrapped.cache_clear = clear
        wrapped.cache_info = info
        return wrapped
    return decorate
