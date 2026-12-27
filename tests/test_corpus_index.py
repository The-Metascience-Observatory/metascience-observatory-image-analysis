"""GPU candidate searches for the corpus screen, held to the numpy reference."""
import cv2
import numpy as np

from metascience_observatory_image_analysis.image_forensics import corpus_index as ci
from metascience_observatory_image_analysis.image_forensics import cross_retrieval as cr


def _texture(seed, h=260, w=340):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (h, w), np.uint8), (0, 0), 1.6)


def _sift(gray, n=300):
    keys, desc = cv2.SIFT_create(nfeatures=2000).detectAndCompute(gray, None)
    order = np.argsort(-np.float64([k.response for k in keys]), kind="stable")[:n]
    return np.clip(np.rint(desc[order]), 0, 255).astype(np.uint8), np.float32([keys[i].pt for i in order])


def test_mirrored_descriptors_are_what_the_mirror_image_gives():
    gray = _texture(1)
    d, p = _sift(gray, 2000)
    dm, pm = _sift(np.ascontiguousarray(gray[:, ::-1]), 2000)
    pm[:, 0] = gray.shape[1] - 1 - pm[:, 0]
    pairs = [(i, int(np.abs(pm - q).sum(1).argmin())) for i, q in enumerate(p)]
    pairs = [(i, j) for i, j in pairs if np.abs(pm[j] - p[i]).sum() < 0.5]
    assert len(pairs) > 100
    a, b = d[[i for i, _ in pairs]].astype(float), dm[[j for _, j in pairs]].astype(float)
    rearranged = np.abs(ci.mirror_descriptors(a) - b).mean()
    assert rearranged < 0.5 * np.abs(a - b).mean() and rearranged < 10
    assert np.array_equal(ci.mirror_descriptors(ci.mirror_descriptors(d)), d)


def _population():
    """Six panels in six papers; panels 0 and 3 share a region, 1 and 4 share
    one mirrored."""
    shared, flipped = _texture(50, 200, 200), _texture(51, 200, 200)
    grays = [_texture(i) for i in range(6)]
    grays[0][20:220, 30:230] = shared
    grays[3][40:240, 100:300] = shared
    grays[1][20:220, 30:230] = flipped
    grays[4][40:240, 100:300] = flipped[:, ::-1]
    descs = [_sift(g)[0] for g in grays]
    starts = np.cumsum([0] + [len(d) for d in descs])
    return np.concatenate(descs), starts, np.repeat(np.arange(6), np.diff(starts))


def test_the_device_search_admits_what_the_numpy_search_admits():
    db, starts, owner = _population()
    paper = np.arange(6)
    cent = ci.train_cells(db, 8, seed=0)
    cell = ci.assign(db, cent, 1)[:, 0]
    probes = ci.assign(db, cent, 3)
    got = ci.search(db, owner, cell, db, owner, probes, paper, tau=0.3, neighbors=8)
    want = cr.search(db, owner, cell, db, owner, probes, paper, tau=0.3, neighbors=8)
    assert len(want[0]) > 50
    assert set(zip(got[0].tolist(), got[1].tolist())) == set(zip(want[0].tolist(), want[1].tolist()))
    # Same weighting as score_pairs, summed over both directions.
    a, b, s = ci.directed_scores(got[0], got[1], owner, 6)
    both: dict = {}
    for x, y, v in zip(a.tolist(), b.tolist(), s.tolist()):
        both[tuple(sorted((x, y)))] = both.get(tuple(sorted((x, y))), 0.0) + v
    ref = cr.score_pairs(want[0], want[1], owner, 6)
    assert both.keys() == ref.keys() and all(abs(both[k] - ref[k]) < 1e-6 for k in ref)
    assert max(ref, key=ref.get) == (0, 3)              # the planted shared region


def test_a_mirrored_copy_is_found_only_through_mirrored_queries():
    db, starts, owner = _population()
    paper = np.arange(6)
    cent = ci.train_cells(db, 8, seed=0)
    cell = ci.assign(db, cent, 1)[:, 0]

    def best_partner_of_1(queries):
        q, o, _ = ci.search(db, owner, cell, queries, owner, ci.assign(queries, cent, 3), paper)
        a, b, s = ci.directed_scores(q, o, owner, 6)
        mine = a == 1
        return (int(b[mine][s[mine].argmax()]), float(s[mine].max())) if mine.any() else (None, 0.0)

    plain, mirrored = best_partner_of_1(db), best_partner_of_1(ci.mirror_descriptors(db))
    assert mirrored[0] == 4 and mirrored[1] > 5 * max(plain[1], 0.2)


def test_nearest_skips_the_query_paper_and_ranks_by_cosine():
    rng = np.random.default_rng(0)
    db = rng.normal(size=(6, 16)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    db[4] = db[1]                                   # a copy in another paper
    paper = np.array([0, 1, 1, 2, 3, -1])
    idx, sim = ci.nearest(db[1:2], db, 2, query_paper=paper[1:2], db_paper=paper)
    assert int(idx[0, 0]) == 4 and float(sim[0, 0]) > 0.999     # not itself, not panel 2
    assert 2 not in idx[0].tolist() and 1 not in idx[0].tolist()
