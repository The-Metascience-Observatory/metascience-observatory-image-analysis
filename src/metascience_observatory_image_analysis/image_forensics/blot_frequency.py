"""DEPRECATED location. This module moved to `image_forensics.blots.frequency`
(the unified blot package, 2026-10-01); this file is a sys.modules ALIAS so
old imports and `monkeypatch`/`mock.patch` targets resolve to the SAME module
object. Do not add code here."""
import sys as _sys

from .blots import frequency as _real

_sys.modules[__name__] = _real
