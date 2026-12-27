"""The cross-paper prefilter records exactly what the CPU verifier would."""
import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics import pair_prefilter as pp

pytest.importorskip("torch")
from metascience_observatory_image_analysis.compute import match  # noqa: E402


def _panel(*, pix_err=None, err=None, err_r=None, digest="d", shape=(10, 10), des=None, des_r=None):
    p = pp._Panel()
    p.pix_err, p.err, p.err_r, p.digest, p.shape = pix_err, err, err_r, digest, shape
    p.des, p.des_r = des, des_r
    p.n = 0 if des is None else len(des)
    p.n_r = 0 if des_r is None else len(des_r)
    return p


def _prefilter(prepared):
    f = pp.PairPrefilter(rows=[{}] * len(prepared), gpu=match.Matcher("cpu"), threads=2)
    f._prepare = lambda i, _reflected: prepared[i]
    return f


def test_outcomes_follow_the_verifiers_order_and_floor():
    rng = np.random.default_rng(0)
    base = np.minimum(255, rng.exponential(40, size=(200, 128))).round().astype(np.float32)
    other = np.minimum(255, rng.exponential(40, size=(150, 128))).round().astype(np.float32)
    prepared = {
        0: _panel(digest="a", des=base, des_r=base),
        1: _panel(digest="b", des=base.copy(), des_r=other),          # survivors (normal)
        2: _panel(digest="c", des=other, des_r=other),                # no survivors
        3: _panel(pix_err="RuntimeError: ValueError: Inventory pixels changed: x"),
        4: _panel(digest="e", err="RuntimeError: TextExclusionIncomplete: excessive_text_mask",
                  err_r="RuntimeError: Other: later"),
        5: _panel(digest="a", des=base, des_r=base),                  # identical pixels to 0
        6: _panel(digest="g", des=base[:1], des_r=base[:1]),          # one descriptor
    }
    verified, handed = [], []

    def verify(pairs, goods):
        verified.extend(pairs)
        handed.extend(goods)
        return [(["hit"], None) for _ in pairs]

    batch = [(0, 1), (0, 2), (0, 3), (3, 4), (0, 4), (0, 5), (0, 6), (4, 2)]
    out = _prefilter(prepared).outcomes(batch, verify)
    assert out[0] == (["hit"], None)                                   # verified
    assert out[1] == ([], None)                                        # ruled out
    assert out[2] == (None, "RuntimeError: ValueError: Inventory pixels changed: x")
    assert out[3] == (None, "RuntimeError: ValueError: Inventory pixels changed: x")   # a's pixels first
    assert out[4] == (None, "RuntimeError: TextExclusionIncomplete: excessive_text_mask")
    assert out[5] == (["hit"], None)                                   # identical pixels: verifier
    assert out[6] == ([], None)                                        # < 2 descriptors
    assert out[7] == (None, "RuntimeError: TextExclusionIncomplete: excessive_text_mask")  # a's features
    assert sorted(verified) == [(0, 1), (0, 5)]
    # The verifier is handed exactly the reference survivor lists, and none
    # for the identical-pixel pair (it reads no features).
    goods = dict(zip(verified, handed))
    assert goods[(0, 5)] is None
    for reflected, train in ((False, base), (True, other)):
        ref = match.cpu_good(base, train, 0.7)
        got = goods[(0, 1)][reflected]
        if len(ref[0]) >= 15:
            assert all(np.array_equal(x, y) for x, y in zip(ref, got))
        else:
            assert len(got[0]) == 0                                    # under the floor


def test_reflected_orientation_alone_licenses_verification():
    rng = np.random.default_rng(2)
    base = np.minimum(255, rng.exponential(40, size=(120, 128))).round().astype(np.float32)
    other = np.minimum(255, rng.exponential(40, size=(120, 128))).round().astype(np.float32)
    prepared = {0: _panel(digest="a", des=base, des_r=other),
                1: _panel(digest="b", des=other, des_r=base.copy())}
    out = _prefilter(prepared).outcomes([(0, 1)], lambda pairs, goods: [(["hit"], None)] * len(pairs))
    assert out == [(["hit"], None)]


def test_tiling_a_sparse_batch_changes_cost_never_an_outcome():
    """Within-paper content pairs, pairs touching a multi-paper content panel
    and retrieval shortlists are SPARSE in source x target; the prefilter
    tiles them. Every outcome and every survivor list must equal the
    whole-matrix computation's."""
    rng = np.random.default_rng(5)
    sets = [np.minimum(255, rng.exponential(40, size=(int(rng.integers(2, 160)), 128))).round()
            .astype(np.float32) for _ in range(40)]
    for k in range(0, 40, 7):                       # planted near-copies: survivors
        sets[k + 1] = np.clip(sets[k] + rng.integers(-2, 3, sets[k].shape), 0, 255).astype(np.float32)
    prepared = {i: _panel(digest=str(i), des=d, des_r=sets[(i * 7) % 40]) for i, d in enumerate(sets)}
    pairs = sorted({(a, b) for a in range(40) for b in range(a + 1, 40)
                    if (b - a) in (1, 2, 13) or (a % 9 == 0 and b > 30)})
    results = {}
    for name, sizes, cost in (("whole", (), 0), ("tiled", (1, 3, 8), 0)):
        f = _prefilter(prepared)
        f.TILE_SOURCES, f.CALL_COST = sizes, cost
        handed = {}

        def verify(batch, goods):
            handed.update(zip(batch, goods))
            return [(["hit"], None) for _ in batch]
        results[name] = (f.outcomes(pairs, verify), handed, dict(f.stats))
    (whole, whole_goods, whole_stats), (tiled, tiled_goods, tiled_stats) = results["whole"], results["tiled"]
    assert tiled == whole and tiled_goods.keys() == whole_goods.keys()
    assert whole_stats["ruled_out"] > 0 and whole_stats["verified"] > 0
    for pair, goods in whole_goods.items():
        for reflected in (False, True):
            assert all(np.array_equal(x, y) for x, y in zip(goods[reflected], tiled_goods[pair][reflected]))
    assert whole_stats["tiles"] == 1 and tiled_stats["tiles"] > 1
    assert tiled_stats["combinations"] < whole_stats["combinations"]


# --- the prefilter inside the content-keyed pair loop (enumeration v3) -------

class _Execution:
    device = "cpu-torch"

    def record(self):
        return {"device": self.device, "workload": "match"}


def _native_inventories(tmp_path):
    """One paper per image: a planted mirrored/resized copy, a brightened
    copy, unrelated textures, and an exact duplicate (exact-identity pass)."""
    import hashlib
    import json
    import cv2
    rng = np.random.default_rng(11)

    def texture(h, w):
        return cv2.equalizeHist(cv2.GaussianBlur(rng.integers(0, 255, (h, w)).astype(np.uint8), (0, 0), 1.5))

    base = texture(260, 300)
    noise = [texture(220, 240) for _ in range(5)]
    images = {"p0": base, "p1": cv2.resize(np.ascontiguousarray(base[:, ::-1]), (330, 286)),
              "p2": np.minimum(base.astype(int) + 5, 255).astype(np.uint8), "p3": noise[0]}
    images.update({f"n{i}": img for i, img in enumerate(noise)})
    # Bytes that pass the inventory's hash check and fail to decode: every
    # pair with this panel is a content FAILURE, retryable, never a negative.
    images["bad"] = None
    paths = {}
    for paper, gray in images.items():
        directory = tmp_path / "corpus" / paper
        directory.mkdir(parents=True)
        if gray is None:
            (directory / "image.png").write_bytes(b"not a png; the verifier cannot decode it")
        else:
            cv2.imwrite(str(directory / "image.png"), gray)
        row = dict(uid=f"{paper}:1", file="image.png", panel={},
                   pixel_sha256=hashlib.sha256((directory / "image.png").read_bytes()).hexdigest())
        path = directory / "manifest.json"
        path.write_text(json.dumps(dict(schema_version=2, paper_id=paper, panels=[row], gaps=[])))
        paths[paper] = path
    return paths


def _gpu_on_torch_cpu(monkeypatch, *, broken=False):
    """`open_matcher` hands back the exact kernel on torch's CPU device (or a
    device whose banks fail), so the integration runs on any machine."""
    class Broken(match.Matcher):
        def bank(self, sets):
            raise RuntimeError("CUDA error: device lost")
    cls = Broken if broken else match.Matcher
    monkeypatch.setattr(match, "open_matcher", lambda log=None: (cls("cpu"), _Execution()))


def _rows(checkpoint, store):
    import sqlite3
    with sqlite3.connect(checkpoint) as db:
        matches = db.execute("SELECT a, b, body FROM matches ORDER BY a, b").fetchall()
        failures = db.execute("SELECT a, b, error FROM failures ORDER BY a, b").fetchall()
    with sqlite3.connect(store) as db:
        content_failures = db.execute(
            "SELECT a, b, body FROM outcomes WHERE status = -1 ORDER BY a, b").fetchall()
    return matches, failures, content_failures


@pytest.mark.parametrize("mode", ["exhaustive", "retrieval"])
def test_run_pairs_with_the_prefilter_equals_the_cpu_path(tmp_path, monkeypatch, mode):
    """Every content-pair path (blocks or shortlist, then content-failure
    retries) goes through the prefilter, and the checkpoint's matches and
    failures are byte-identical to the CPU-only run's."""
    from metascience_observatory_image_analysis.image_forensics.exhaustive_pairs import run_pairs
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    paths = _native_inventories(tmp_path)
    manifests = list(paths.values())
    kwargs = dict(batch_size=7, mode=mode,
                  retrieval={"top_per_panel": 0} if mode == "retrieval" else None)

    def run(tag, workers):
        db, store = tmp_path / f"{tag}.sqlite", tmp_path / f"{tag}.store.sqlite"
        first = run_pairs(manifests, db, workers=workers, store=store, **kwargs)
        out = _rows(db, store)
        final = run_pairs(manifests, db, workers=workers, retry_failed=True, store=store, **kwargs)
        return first, out, final, _rows(db, store)

    cpu_first, cpu_out, cpu_final, cpu_rows = run("cpu", 1)
    assert cpu_first["prefilter"]["active"] is False
    assert cpu_rows[0], "the planted copies must match"
    if mode == "exhaustive":
        # Retrieval never shortlists a panel it cannot read (owners_unavailable).
        # 10 papers, 9 content panels (p3 and n0 share pixels).
        assert len(cpu_out[2]) == 8, "the undecodable panel fails each of its content pairs"
    assert cpu_rows[2] == cpu_out[2] and cpu_final["failed"] == cpu_first["failed"]

    _gpu_on_torch_cpu(monkeypatch)
    from metascience_observatory_image_analysis.image_forensics import exhaustive_pairs
    pooled, handed = exhaustive_pairs._pooled, []

    def spy(pool, table, batch, goods=None):
        handed.extend(g for g in (goods or []) if g is not None)
        return pooled(pool, table, batch, goods)
    monkeypatch.setattr(exhaustive_pairs, "_pooled", spy)
    for tag, workers in (("gpu1", 1), ("gpu2", 2)):
        first, out, final, rows = run(tag, workers)
        # With a pool, the survivor lists reach the worker processes.
        assert bool(handed) == (workers > 1)
        assert out == cpu_out, f"{tag}: first pass differs from the CPU path"
        assert rows == cpu_rows, f"{tag}: after retry differs from the CPU path"
        for state in (first, final):
            assert state["prefilter"]["active"] is True and state["prefilter"]["fallback"] is None
            assert state["prefilter"]["execution"] == {"device": "cpu-torch", "workload": "match"}
        stats = first["prefilter"]["stats"]
        assert stats["pairs"] == first["timing"]["pairs"] > 0
        assert stats["verified"] > 0, stats
        if mode == "exhaustive":
            assert stats["ruled_out"] > 0, stats      # the shortlist is all near-candidates
        assert stats["failed"] == len(cpu_out[2])
        # The retry ran through the prefilter too.
        assert final["prefilter"].get("stats", {}).get("pairs", 0) == len(cpu_out[2])
        for key in ("total", "attempted", "completed", "failed", "matches", "status"):
            assert first[key] == cpu_first[key] and final[key] == cpu_final[key], key


def test_a_device_failure_falls_back_to_the_cpu_path_for_the_rest_of_the_run(tmp_path, monkeypatch):
    from metascience_observatory_image_analysis.image_forensics.exhaustive_pairs import run_pairs
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    manifests = list(_native_inventories(tmp_path).values())
    cpu = run_pairs(manifests, tmp_path / "cpu.sqlite", workers=1, batch_size=7,
                    store=tmp_path / "cpu.store.sqlite")
    _gpu_on_torch_cpu(monkeypatch, broken=True)
    fell = run_pairs(manifests, tmp_path / "fell.sqlite", workers=1, batch_size=7,
                     store=tmp_path / "fell.store.sqlite")
    assert fell["prefilter"]["active"] is False
    assert fell["prefilter"]["fallback"] == "RuntimeError: CUDA error: device lost"
    assert _rows(tmp_path / "fell.sqlite", tmp_path / "fell.store.sqlite") == \
        _rows(tmp_path / "cpu.sqlite", tmp_path / "cpu.store.sqlite")
    assert fell["completed"] == cpu["completed"] and fell["matches"] == cpu["matches"] > 0
