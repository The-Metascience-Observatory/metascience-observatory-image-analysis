"""Paths for the optional local PMC pilot. Importing this module never starts a scan."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ReusePaths:
    root: Path

    @classmethod
    def configured(cls):
        return cls(
            Path(os.environ.get("METASCIENCE_REUSE_ROOT") or "pmc-reuse").expanduser().resolve()
        )

    @property
    def shards(self):
        paths = os.environ.get("METASCIENCE_REUSE_SHARDS")
        if not paths:
            return (self.root / "prep" / "shards",)
        entries = paths.split(os.pathsep)
        if any(not p.strip() for p in entries):
            raise ValueError("Empty entry in METASCIENCE_REUSE_SHARDS")
        return tuple(Path(p).expanduser().resolve() for p in entries)

    @property
    def mirror(self):
        return (
            Path(os.environ.get("METASCIENCE_REUSE_MIRROR") or self.root / "mirror")
            .expanduser()
            .resolve()
        )

    @property
    def review(self):
        return (
            Path(os.environ.get("METASCIENCE_REUSE_REVIEW") or self.root / "review")
            .expanduser()
            .resolve()
        )
