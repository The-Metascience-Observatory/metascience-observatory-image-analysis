"""Source directories admitted to an isolated analysis workspace.

This selection affects which pixels reach the detector, so it is fingerprinted
separately from archive packaging. Never copy generated panels or prior figures
back in as new image sources.
"""
from __future__ import annotations


def source_directory(name: str) -> bool:
    from .panels import _SUPPLEMENT_SUBDIRS

    return (name in {*_SUPPLEMENT_SUBDIRS, "supplements", "markdown"}
            or name.endswith(("_figures", "_images")))
