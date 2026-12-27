"""Compatibility alias; canonical implementation is in forensic_metascience_ai_toolkit.history_publication."""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module("forensic_metascience_ai_toolkit.history_publication")
if __name__ == "__main__":
    raise SystemExit(_impl.main())
else:
    _sys.modules[__name__] = _impl
