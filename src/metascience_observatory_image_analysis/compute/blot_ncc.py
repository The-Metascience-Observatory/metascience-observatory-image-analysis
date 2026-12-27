"""The blot strip matcher's alignment search (`blots.strips._masked_ncc`) on
an accelerator, batched.

The CPU path aligns one strip pair at a time: for each of up to six
candidates (identity / mirror / rot180 x one or two scales) it computes an
overlap-normalised NCC over every offset -- one real FFT for the cross term,
integral images for the per-offset sums -- and keeps the best offset that
clears the blot rules (band centres within `max_dy`, overlap at least
`min_overlap` columns and 60% of the shorter strip's height, variance on both
sides). A paper compares up to 25,000 strip pairs, and a 72,829-pair paper
was ~27 min of this on one core (2026-10-01).

Here ONE strip A is aligned against MANY candidates at once: the candidates
are zero-padded at the bottom/right to a common shape, which leaves every
real pixel's offset unchanged (the cross term's index maps to b's top-left at
`i - (Hb - 1)` for the padded height Hb, for every candidate alike), and the
per-offset sums are read from per-candidate integral images over each
candidate's TRUE extent, exactly as the CPU computes them. Only
(r, dy, dx, overlap_w) per candidate leaves the device.

NOT bit-identical: a different FFT library rounds differently (~1e-12 on
the cross term). The machine-local qualification (`compute-calibrate-blot`)
requires the same alignment and shape_r to 1e-9 on real strip pairs, and a
measured speedup over the CPU on them, or the device is not used.

float64 throughout, for the same reason as tier 6 (`compute/overlap.py`):
`saa - sa*sa/n` is a difference of large sums of squares.
"""
from __future__ import annotations

import os

import numpy as np

ALGORITHM = {"name": "blot_strip_ncc", "dtype": "float64", "fft": "torch.rfft2",
             "window_sums": "integral_images", "reduction": "argmax_first_row_major",
             "rules": "blots.strips._masked_ncc", "version": 1}

#: Device working memory one batch may use. Peak use per item is about
#: three float64 planes of its padded correlation map (the FFT product and
#: the inverse) plus a few row-restricted planes.
BATCH_BYTES = 768 * 1024**2
_MAP_PLANES = 4


def _integral(torch, x):
    """(..., H+1, W+1) integral image, float64, leading zero row/column."""
    ii = torch.cumsum(torch.cumsum(x, dim=-2), dim=-1)
    return torch.nn.functional.pad(ii, (1, 0, 1, 0))


def _stack(torch, device, arrays, H, W):
    """Zero-padded (K, H, W) float64 on the device. Sent in the arrays' own
    precision when that is float32 (the blot crops are) and widened on the
    device -- exact, and half the bytes of the slowest step."""
    dt = np.float32 if all(x.dtype == np.float32 for x in arrays) else np.float64
    host = np.zeros((len(arrays), H, W), dtype=dt)
    for k, x in enumerate(arrays):
        host[k, :x.shape[0], :x.shape[1]] = x
    return torch.from_numpy(host).to(device).to(torch.float64)


def _batch(torch, device, items):
    """Best (r, dy, dx, overlap_w) of each (a, b, min_ov, max_dy, ca, cb) item.

    Each item carries its own A and B, zero-padded at the bottom/right to the
    batch's largest; padding moves no real pixel's offset. Only the rows the
    blot rules can accept are evaluated -- band centres within `max_dy` --
    gathered with one row of slack each side and then held to the CPU's exact
    test, so the kept set is the CPU's."""
    K = len(items)
    # Many items share one A (a strip against its many partners): each
    # distinct A crosses to the device once and is indexed there.
    a_index, uniq = [], {}
    for it in items:
        a_index.append(uniq.setdefault(id(it[0]), len(uniq)))
    a_list = [None] * len(uniq)
    for it, k in zip(items, a_index):
        a_list[k] = it[0]
    ha_n = np.array([it[0].shape[0] for it in items]); wa_n = np.array([it[0].shape[1] for it in items])
    hb_n = np.array([it[1].shape[0] for it in items]); wb_n = np.array([it[1].shape[1] for it in items])
    Ha, Wa, Hb, Wb = int(ha_n.max()), int(wa_n.max()), int(hb_n.max()), int(wb_n.max())
    Hs, Ws = Ha + Hb - 1, Wa + Wb - 1
    A_u = _stack(torch, device, a_list, Ha, Wa)
    a_idx = torch.from_numpy(np.asarray(a_index)).to(device)
    B = _stack(torch, device, [it[1] for it in items], Hb, Wb)
    T = lambda x, dt=None: torch.from_numpy(np.asarray(x, dtype=dt)).to(device)   # noqa: E731
    ha, wa, hb, wb = T(ha_n), T(wa_n), T(hb_n), T(wb_n)
    min_ov = T([it[2] for it in items]); max_dy = T([it[3] for it in items], np.float64)
    ca = T([it[4] for it in items], np.float64); cb = T([it[5] for it in items], np.float64)

    # Rows: offsets ii with |ii + cb - ca| <= max_dy, plus one row of slack.
    lo = torch.floor(ca - cb - max_dy).to(torch.int64) - 1
    R = int((torch.ceil(ca - cb + max_dy).to(torch.int64) + 1 - lo).max()) + 1
    ii = lo[:, None] + torch.arange(R, device=device)[None, :]            # (K, R)
    jj = torch.arange(Ws, device=device)[None, :] - (Wb - 1)              # (1, Ws)
    rows = (ii + (Hb - 1)).clamp(0, Hs - 1)                                # map rows

    sab = torch.fft.irfft2(torch.fft.rfft2(A_u, s=(Hs, Ws))[a_idx]
                           * torch.fft.rfft2(torch.flip(B, dims=(1, 2)), s=(Hs, Ws)), s=(Hs, Ws))
    ar = torch.arange(K, device=device)
    sab = sab[ar[:, None], rows]                                           # (K, R, Ws)

    ra0, ra1 = torch.minimum(ii.clamp(min=0), ha[:, None]), torch.minimum((ii + hb[:, None]).clamp(min=0), ha[:, None])
    ca0, ca1 = torch.minimum(jj.clamp(min=0), wa[:, None]), torch.minimum((jj + wb[:, None]).clamp(min=0), wa[:, None])
    ov_h, ov_w = ra1 - ra0, ca1 - ca0
    n = (ov_h[:, :, None] * ov_w[:, None, :]).clamp(min=1).to(torch.float64)

    kk = ar[:, None, None]
    a_kk = a_idx[:, None, None]

    def rect(I, r0, r1, c0, c1, idx=kk):
        return (I[idx, r1[:, :, None], c1[:, None, :]] - I[idx, r0[:, :, None], c1[:, None, :]]
                - I[idx, r1[:, :, None], c0[:, None, :]] + I[idx, r0[:, :, None], c0[:, None, :]])
    ia_u, iaa_u = _integral(torch, A_u), _integral(torch, A_u * A_u)
    ib, ibb = _integral(torch, B), _integral(torch, B * B)
    sa, saa = rect(ia_u, ra0, ra1, ca0, ca1, a_kk), rect(iaa_u, ra0, ra1, ca0, ca1, a_kk)
    # Rows/columns in b's own frame. The band-centre window can place a row
    # wholly outside B (rejected by `row_ok` below), so the gather indices
    # are clamped into the integral image first: an out-of-range index is a
    # device-side assert, not a -1.
    rb0, rb1 = (ra0 - ii).clamp(0, Hb), (ra1 - ii).clamp(0, Hb)
    cb0, cb1 = (ca0 - jj).clamp(0, Wb), (ca1 - jj).clamp(0, Wb)
    sb, sbb = rect(ib, rb0, rb1, cb0, cb1), rect(ibb, rb0, rb1, cb0, cb1)
    va = saa - sa * sa / n
    vb = sbb - sb * sb / n
    ncc = (sab - sa * sb / n) / torch.sqrt(va.clamp(min=1e-6) * vb.clamp(min=1e-6))
    dy_c = ii.to(torch.float64) + cb[:, None] - ca[:, None]
    hmin = torch.minimum(ha, hb).to(torch.float64)
    row_ok = ((dy_c.abs() <= max_dy[:, None]) & (ov_h.to(torch.float64) >= 0.6 * hmin[:, None])
              & (ii >= -(hb[:, None] - 1)) & (ii <= ha[:, None] - 1))
    ok = (row_ok[:, :, None] & (ov_w >= min_ov[:, None])[:, None, :]
          & (jj >= -(wb[:, None] - 1))[:, None, :] & (jj <= wa[:, None] - 1)[:, None, :]
          & (va / n > 1.0) & (vb / n > 1.0))
    ncc = torch.where(ok, ncc, torch.full_like(ncc, -1.0))
    flat = ncc.reshape(K, -1)
    best = torch.argmax(flat, dim=1)                                      # first maximum, as numpy's
    r = flat[ar, best]
    i, j = best // Ws, best % Ws
    dy, dx, ow = ii[ar, i], jj[0, j], ov_w[ar, j]
    r, dy, dx, ow = (x.cpu().numpy() for x in (r, dy, dx, ow))           # one sync per batch
    return [(float(r[k]), int(dy[k]), int(dx[k]), int(ow[k]) if r[k] > -1 else 0) for k in range(K)]


def pairs_on(device: str, items: list, *, batch_bytes: int = BATCH_BYTES) -> list[tuple[float, int, int, int]]:
    """`[_masked_ncc(a, b, min_ov, max_dy, ca, cb) for a, b, min_ov, max_dy, ca, cb in items]`
    on `device`, in batches of similar shape. Same inputs, same index
    convention, same rules."""
    import torch
    if device == "mps":
        raise RuntimeError("blot_ncc: MPS has no float64; the CPU path is used")
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out: list = [None] * len(items)
    if not items:
        return out
    # Similar padded map shapes together, so padding to a batch's largest wastes little.
    order = sorted(range(len(items)), key=lambda k: (items[k][0].shape[0] + items[k][1].shape[0],
                                                     items[k][0].shape[1] + items[k][1].shape[1]))
    with torch.no_grad():
        batch: list[int] = []
        H = W = 0
        for k in order:
            h = items[k][0].shape[0] + items[k][1].shape[0]
            w = items[k][0].shape[1] + items[k][1].shape[1]
            nH, nW = max(H, h), max(W, w)
            if batch and (len(batch) + 1) * nH * nW * 8 * _MAP_PLANES > batch_bytes:
                for kk_, v in zip(batch, _batch(torch, device, [items[x] for x in batch])):
                    out[kk_] = v
                batch, nH, nW = [], h, w
            batch.append(k)
            H, W = nH, nW
        if batch:
            for kk_, v in zip(batch, _batch(torch, device, [items[x] for x in batch])):
                out[kk_] = v
    return out


class LocalDevice:
    """The alignment search on the device INSIDE the blot-scan worker, under a
    host-wide device lease (the pattern of `compute.overlap.LocalDevice`): a
    paper's thousands of small strip pairs pay one CUDA initialisation, never
    a broker round trip each."""

    def __init__(self, device: str, work_bytes: int = 2 * 1024**3):
        import torch
        from .contracts import DeviceBudget
        from .devices import discover
        from .leases import HostLeases
        if not device.startswith("cuda"):
            raise RuntimeError("blot_ncc: in-process execution is CUDA only")
        report = discover()
        dev = next((d for d in report["devices"] if d["device"] == device), None)
        if dev is None:
            raise RuntimeError(f"blot_ncc: {device} not present")
        ceiling = (int(os.environ["METASCIENCE_GPU_MEMORY_BYTES"])
                   if "METASCIENCE_GPU_MEMORY_BYTES" in os.environ else None)
        reserve = (int(os.environ["METASCIENCE_GPU_RESERVE_BYTES"])
                   if "METASCIENCE_GPU_RESERVE_BYTES" in os.environ else None)
        budget = DeviceBudget.resolve(dev["total_bytes"], dev["total_bytes"],
                                      ceiling=ceiling, reserve=reserve)
        free_now = max(0, dev["free_bytes"] - budget.reserve_bytes)
        self.work_bytes = int(min(work_bytes, budget.ceiling_bytes // 4, free_now))
        if self.work_bytes < 256 * 1024**2:
            raise MemoryError(f"blot_ncc: too little free memory on {device}")
        self.device, self.torch = device, torch
        self._key = None
        torch.cuda.set_device(device)
        key = f"blot-ncc-{os.getpid()}-{id(self)}"
        if not HostLeases().reserve_device(key, os.getpid(), dev.get("uuid") or device,
                                           self.work_bytes, budget.ceiling_bytes):
            raise MemoryError(f"blot_ncc: no device lease for {self.work_bytes} bytes on {device}")
        self._key = key

    def pairs(self, items):
        return pairs_on(self.device, items, batch_bytes=min(BATCH_BYTES, self.work_bytes // 2))

    def close(self):
        if self._key is not None:
            from .leases import HostLeases
            HostLeases().release(self._key)
            self._key = None
        self.torch.cuda.empty_cache()
