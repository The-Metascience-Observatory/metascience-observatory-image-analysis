"""Pasted-patch search: a region of one panel whose noise is not the panel's.

A self-contained, deterministic, model-free module. It is NOT called by the
sweep and none of its files are in `retain.FINGERPRINT_FILES`, so importing,
changing or deleting it moves no detector answer. Its only consumers are its
own benchmark (`bench.py`, CLI `image-patch-benchmark`) and its tests.

    detector.patch_candidates(gray, valid=None) -> dict   the measurement
    inject.inject(...) / inject.degrade(...)              synthetic positives
    bench.run(...)                                         null + recall record

Turning it on in the sweep is deliberately a separate, later step (an
`EXPERIMENTS` entry calling `patch_candidates` per Blots/Microscopy panel),
to be taken only after the benchmark meets its targets. Until then the
switch is simply: nothing imports it.
"""
from .detector import patch_candidates

__all__ = ["patch_candidates"]
