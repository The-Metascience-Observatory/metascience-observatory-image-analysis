"""Tier 6 (`overlap_field`) masked NCC on an accelerator.

The CPU path computes Padfield's masked normalised cross-correlation over
every translation with complex128 `numpy.fft` and then reads four numbers off
the map: where its maximum is, the maximum, the best value outside
`SIDELOBE_RADIUS` px of it, and the overlap fraction there. This module
computes the same map in float64 on CUDA or MPS (`torch.fft.rfft2` -- a real
input's spectrum is Hermitian, so half of it is the whole answer) and returns
ONLY those four numbers: a 2,000 x 2,000 float64 map never crosses a process
boundary.

NOT bit-identical, and not claimed to be. A different FFT library rounds
differently; measured on the RTX 5090 (2026-10-01) the map differs from the
CPU's by at most 2.5e-14, and the reported block rounds to 4 decimals. Dan's
decision (2026-10-01): the device result is used directly, and its
differences are accepted only as the image gate measures them, per item. The
machine-local qualification (`compute-calibrate-overlap`) is the sanity floor
under that: the same argmax and the same rounded block on real pairs, or the
device is not used.

float64 is not optional. `saa - sa*sa/n` is a difference of two sums of
squares over up to a million pixels (~1e11); float32's 24-bit mantissa loses
the variance entirely on a dark field.
"""
from __future__ import annotations

import numpy as np

ALGORITHM = {"name": "masked_ncc_peak", "dtype": "float64", "fft": "torch.rfft2",
             "reduction": "argmax_first,sidelobe_window", "version": 1}


def _maps(torch, a, b, ma, mb, masked, *, min_frac, min_var):
    ha, wa = a.shape
    hb, wb = b.shape
    H, W = ha + hb - 1, wa + wb - 1

    def F(x):
        return torch.fft.rfft2(x, s=(H, W))

    def I(x):
        return torch.fft.irfft2(x, s=(H, W))

    def flip(x):
        return torch.flip(x, dims=(0, 1))

    a, b = a * ma, b * mb
    Fa, Fb = F(a), F(flip(b))
    Fma, Fmb = F(ma), F(flip(mb))
    population = torch.clamp(torch.round(I(Fma * Fmb)), min=0.0)   # a count: see overlap_field
    n = torch.clamp(population, min=1.0)
    sab = I(Fa * Fb)
    sa = I(Fa * Fmb)
    sb = I(Fma * Fb)
    va = I(F(a * a) * Fmb) - sa * sa / n
    vb = I(Fma * F(flip(b * b))) - sb * sb / n
    ncc = (sab - sa * sb / n) / torch.sqrt(torch.clamp(va, min=1e-9) * torch.clamp(vb, min=1e-9))
    smaller = float(min(a.numel(), b.numel()))
    ok = (n >= min_frac * smaller) & (va / n >= min_var) & (vb / n >= min_var)
    ncc = torch.where(ok, ncc, torch.full_like(ncc, -1.0))
    frac = (population if masked else n) / smaller
    return ncc, frac


def peak(a, b, valid_a=None, valid_b=None, *, device, radius=None, release=True) -> dict:
    """The four numbers `overlap_field.measure` reads off the masked NCC map
    of b over a, computed on `device`. Same inputs, same index convention."""
    import torch
    from ..image_forensics import overlap_field as of

    radius = of.SIDELOBE_RADIUS if radius is None else radius
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if device == "mps":
        # MPS has no float64; the map would lose its variances (module doc).
        raise RuntimeError("overlap: MPS has no float64; the CPU path is used")

    def t(x):
        return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float64), device=device)

    a_np, b_np = np.asarray(a, np.float64), np.asarray(b, np.float64)
    masked = valid_a is not None or valid_b is not None
    ma = np.ones_like(a_np) if valid_a is None else np.asarray(valid_a, dtype=float)
    mb = np.ones_like(b_np) if valid_b is None else np.asarray(valid_b, dtype=float)
    if ma.shape != a_np.shape or mb.shape != b_np.shape:
        raise ValueError('Eligibility dimensions differ from overlap pixels')
    with torch.no_grad():
        ncc, frac = _maps(torch, t(a_np), t(b_np), t(ma), t(mb), masked,
                          min_frac=of.OVERLAP_MIN_FRAC, min_var=of.TEXTURE_MIN_VAR)
        flat = int(torch.argmax(ncc))           # first maximum, as numpy's
        i, j = divmod(flat, ncc.shape[1])
        top = float(ncc[i, j])
        ncc[max(0, i - radius):i + radius + 1, max(0, j - radius):j + radius + 1] = -1.0
        side = float(ncc.max())
        out = {"i": int(i), "j": int(j), "peak": top, "sidelobe": side,
               "frac": float(frac[i, j]), "shape": [int(ncc.shape[0]), int(ncc.shape[1])]}
    del ncc, frac
    if release and device.startswith("cuda"):
        # Twelve padded float64 maps per pair, cached by torch, would stay
        # charged to the model process that also holds CRAFT; a lane over its
        # share is reaped by the broker. Return them now (~1 ms).
        torch.cuda.empty_cache()
    return out


def peak_bytes(shape_a, shape_b) -> int:
    """Device memory a `peak` call needs: ~12 live float64 maps of the padded
    size, half of them complex at half width, plus the inputs."""
    H = shape_a[0] + shape_b[0] - 1
    W = shape_a[1] + shape_b[1] - 1
    return int(16 * H * W * 8 + 256 * 1024**2)


class LocalDevice:
    """Tier 6 on the device INSIDE the paper's process: no temporary file, no
    broker round trip, no queue behind other papers' CRAFT requests.

    MEASURED 2026-10-01 (20 Masliah papers, RTX 5090): through the broker a
    tier-6 pair cost 34-72 ms against a 2-18 ms kernel, and tier 6 was the
    largest stage of a paper once CRAFT was fast. A paper with many sibling
    pairs pays one CUDA initialisation here instead. Its working memory is a
    host-wide device lease, as the cross-paper matcher holds; a pair larger
    than one concurrent share of it goes the broker way instead."""

    def __init__(self, device: str, work_bytes: int, concurrency: int):
        import torch
        from .contracts import DeviceBudget
        from .devices import discover
        from .leases import HostLeases
        if not device.startswith("cuda"):
            raise RuntimeError("overlap: in-process execution is CUDA only")
        self.torch, self.device = torch, device
        report = discover()
        dev = next((d for d in report["devices"] if d["device"] == device), None)
        if dev is None:
            raise RuntimeError(f"overlap: {device} not present")
        budget = DeviceBudget.resolve(dev["total_bytes"], dev["total_bytes"])
        free_now = max(0, dev["free_bytes"] - budget.reserve_bytes)
        self.work_bytes = int(min(work_bytes, budget.ceiling_bytes // 4, free_now))
        self.per_call = self.work_bytes // max(1, concurrency)
        if self.per_call < peak_bytes((64, 64), (64, 64)):
            raise MemoryError(f"overlap: too little free memory on {device}")
        import os
        self._key = f"overlap-{os.getpid()}-{id(self)}"
        if not HostLeases().reserve_device(self._key, os.getpid(), dev.get("uuid") or device,
                                           self.work_bytes, budget.ceiling_bytes):
            self._key = None
            raise MemoryError(f"overlap: no device lease for {self.work_bytes} bytes on {device}")
        torch.cuda.set_device(device)

    def fits(self, shape_a, shape_b) -> bool:
        return peak_bytes(shape_a, shape_b) <= self.per_call

    def peak(self, a, b, valid_a=None, valid_b=None) -> dict:
        return peak(a, b, valid_a, valid_b, device=self.device, release=False)

    def close(self):
        if self._key is not None:
            from .leases import HostLeases
            HostLeases().release(self._key)
            self._key = None
        self.torch.cuda.empty_cache()
