"""One preparation pass over the PMC OA mirror for the corpus re-use search.

Each figure is read ONCE and everything the later searches need is written to
packed shard files: panel boxes and types from the learned detector, each
image panel's strongest SIFT descriptors with their positions, its whole-panel
copy descriptor (`copy_descriptor`), a pixel hash and (optionally, for pilots)
the panel pixels. `Graphs` panels are counted and
withheld, as in the within-paper detector. One `.npz` + `.json` pair holds a
whole chunk of figures; nothing is written per panel.

What this lane does NOT do, by design and on the record of every shard:
text regions are not localised (CRAFT at ~10 images/s is ~45 days for the
corpus), so descriptors here are UNMASKED; masks are applied when a candidate
pair is verified. A figure that cannot be read or typed is recorded with its
reason and is never counted as "no panels".

The panel model runs in this process on the GPU through the shipped
`panel_detector._detect_panels_impl` (same pre/post-processing, same provider
settings as the compute worker), from several threads of ONE process. MEASURED
2026-11-19 on the RTX 5090 shared with another job: the managed per-image
path is 0.31 s/figure; the model alone is 93 images/s in one stream and 143
in four.

Acquisition-side packaging: not fingerprinted, no stamp flag.

    python -m metascience_observatory_image_analysis.image_forensics.corpus_prep \
        MIRROR OUT --articles 10000 --keep-pixels
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from . import corpus_article_kinds, corpus_identity, corpus_roles, text_boxes
from .pmc_oa_mirror import article_dir, shard_dir

VERSION = 1
PER_PANEL = 400          # as cross_retrieval.PARAMETERS['per_panel']
MIN_SIDE = 64            # px; smaller files are icons and equation images
CHUNK = 400              # figures per shard
EXCLUDED_CLASS = "Graphs"
BLOT_CLASS = "Blots"
#: Long side, in pixels, above which a figure is reduced before anything runs
#: on it. PMC figures are web renditions (99% under 1.3 megapixels), but the
#: mirror also holds supplementary scans: MEASURED 2026-11-21 on 42,527 trial
#: figures, 0.66% exceed 1600 x 1600 and the largest is 146 megapixels. Sixteen
#: threads meeting a folder of those took the process from 6 GB to 15 GB in
#: three minutes (decoded pixels plus SIFT's pyramid) and it stalled against
#: its memory limit. Boxes and keypoints of a reduced figure are in the
#: REDUCED frame; the row records `scale`.
MAX_SIDE = 2000
PIXEL_JPEG_QUALITY = 90
#: Bytes of figure files read in ONE burst by ONE reader at a time (all
#: threads and processes writing to one output folder share the lock). The
#: mirror is on a hard drive. MEASURED 2026-11-21, cold files: one reader in
#: key order 272-284 files/s; six readers in six folders 193 files/s in total;
#: eighteen readers 143 files/s, each file waiting 112 ms. The first 500,000
#: figure trial (18 threads) spent 70 of its 158 ms per figure waiting there.
#: 0 reads each file when it is needed, with no lock, as before.
READ_BURST_BYTES = 64 << 20
READ_LOCK_NAME = ".read.lock"


@contextlib.contextmanager
def _read_lock(out_dir: Optional[str]):
    """Exclusive across threads AND processes: `flock` is held per open file,
    and every burst opens the lock file itself."""
    if out_dir is None:
        yield
        return
    import fcntl
    with open(Path(out_dir) / READ_LOCK_NAME, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def figure_path(root: Path, key: str) -> Path:
    return shard_dir(root, key.split("/", 1)[0]) / key


def load_marks(shared_files: Optional[Path]) -> set[str]:
    """md5s of stage 0's `shared_mark` files (journal furniture)."""
    marks: set[str] = set()
    if shared_files:
        with gzip.open(shared_files, "rt") as fh:
            next(fh)
            for line in fh:
                parts = line.split("\t", 5)
                if parts[4] == "shared_mark":
                    marks.add(parts[0])
    return marks


def manifest_paths(root: Path, manifest_list: Optional[Path] = None) -> list[Path]:
    """Every shard manifest, in a stable order. Listing 8,593 shard folders
    takes minutes on a busy disk (MEASURED 2026-11-19: 95 s for 1,316 during a
    copy), so the list is cached in `manifest_list` when one is named.
    A cached list does NOT see shard folders created after it was written:
    delete it after new downloads add folders."""
    if manifest_list and Path(manifest_list).exists():
        return [Path(line) for line in Path(manifest_list).read_text().splitlines() if line]
    paths = list(corpus_identity.manifests(root))
    if manifest_list:
        Path(manifest_list).write_text("".join(f"{p}\n" for p in paths))
    return paths


def corpus_chunks(root: Path, *, chunk: int = 1000, marks: frozenset = frozenset(),
                  manifest_list: Optional[Path] = None, counters: Optional[Counter] = None,
                  folders: int = 0, seed: int = 0, shard: tuple[int, int] = (0, 1)):
    """Yield (chunk id, figures) for EVERY figure of the mirror, one shard
    folder after another and in key order inside it, so reads stay within one
    directory at a time. Ids are `<folder>-<n>`: POSITIONAL slices of the
    folder's sorted keys, so a download that lands in an existing folder
    shifts every later slice. `run` therefore resumes by FIGURE, not by id:
    see `run` for how a sealed folder takes its new and changed figures.

    `folders` > 0 takes that many WHOLE shard folders, drawn at random with
    `seed`: a trial run whose chunks are exactly the ones the full run would
    write, so the full run skips them. Settings are NOT compared on resume;
    `summarize` reports every setting that differs between sealed chunks
    under `mixed_settings`.

    `shard` = (i, n) keeps every n-th folder starting at the i-th, so n
    processes can each take a disjoint share of the same list."""
    paths = manifest_paths(root, manifest_list)
    if folders:
        rng = random.Random(seed)
        paths = sorted(rng.sample(paths, min(folders, len(paths))))
    paths = paths[shard[0]::shard[1]]
    for path in paths:
        rows, bad = corpus_identity.manifest_rows(path)
        figures = []
        for key in sorted(rows):
            md5, size = rows[key]
            if md5 in marks:
                if counters is not None:
                    counters["withheld_shared_marks"] += 1
                continue
            figures.append({"key": key, "md5": md5, "size": size})
        if counters is not None:
            counters["manifests"] += 1
            counters["figures"] += len(figures)
            counters["malformed_manifest_lines"] += bad
        for start in range(0, len(figures), chunk):
            yield f"{path.parent.name}-{start // chunk:04d}", figures[start:start + chunk]


def sample_figures(root: Path, n_articles: int, *, seed: int = 0, per_manifest: int = 25,
                   marks: frozenset = frozenset(),
                   manifest_list: Optional[Path] = None) -> tuple[list[dict], dict]:
    """Figures of ~`n_articles` articles drawn from seeded random manifests.

    A cluster sample (up to `per_manifest` articles from each chosen shard
    folder), so it spans the PMCID range without reading every manifest.
    Articles with no figure never appear in a manifest's figure rows, so the
    sample is of articles THAT HAVE figures.
    """
    rng = random.Random(seed)
    paths = manifest_paths(root, manifest_list)
    rng.shuffle(paths)
    figures: list[dict] = []
    articles = withheld = 0
    for path in paths:
        if articles >= n_articles:
            break
        rows, _ = corpus_identity.manifest_rows(path)
        by_article: dict[str, list[str]] = {}
        for key in rows:
            by_article.setdefault(key.split("/", 1)[0], []).append(key)
        names = sorted(by_article)
        rng.shuffle(names)
        for name in names[:min(per_manifest, n_articles - articles)]:
            articles += 1
            for key in sorted(by_article[name]):
                md5, size = rows[key]
                if md5 in marks:
                    withheld += 1
                    continue
                figures.append({"key": key, "md5": md5, "size": size})
    return figures, {"articles": articles, "figures": len(figures),
                     "withheld_shared_marks": withheld, "seed": seed}


# ------------------------------------------------------------------- workers

_LOCAL = threading.local()      # one SIFT object per thread: it is not shareable
_SHARED: dict = {}
_SHARED_LOCK = threading.Lock()


CUDA_WAIT_ENV = "METASCIENCE_CUDA_WAIT"
_CUDA_WAIT_FLAGS = {"spin": 1, "yield": 2, "blocking": 4}


def _set_cuda_wait(mode: str) -> None:
    """How a thread waits for the device: `spin` burns a core per waiting
    thread (CUDA's choice when cores outnumber contexts), `blocking` sleeps.
    Scheduling only; no result depends on it. It must be set before the
    process creates its CUDA context, and applies to every library sharing
    that context (torch, onnxruntime's CUDA and TensorRT providers)."""
    if not mode:
        return
    if mode not in _CUDA_WAIT_FLAGS:
        raise ValueError(f"${CUDA_WAIT_ENV} must be one of {sorted(_CUDA_WAIT_FLAGS)}, not {mode!r}")
    import ctypes
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError(f"${CUDA_WAIT_ENV} was read after the CUDA context was created")
    code = ctypes.CDLL("libcudart.so.12").cudaSetDeviceFlags(_CUDA_WAIT_FLAGS[mode])
    if code != 0:
        raise RuntimeError(f"cudaSetDeviceFlags({mode}) failed with CUDA error {code}")


def _use_gpu_runtime() -> None:
    # Inference in THIS process: the shipped panel code dispatches to the
    # compute broker unless it believes it is the worker.
    os.environ["METASCIENCE_COMPUTE_WORKER"] = "1"
    # onnxruntime-gpu finds cuDNN/CUDA through torch's bundled libraries, as
    # in compute/worker.py. Without this the session falls back to CPU and the
    # shipped panel code refuses it (MEASURED 2026-11-19: the first pilot).
    import torch  # noqa: F401
    _set_cuda_wait(os.environ.get(CUDA_WAIT_ENV, ""))
    # The host's site-packages hold a CPU-only onnxruntime; the isolated GPU
    # runtime must come first on sys.path BEFORE onnxruntime is first imported.
    # The host's install is never touched.
    if "onnxruntime" in sys.modules:
        raise RuntimeError("onnxruntime was imported before the GPU runtime was selected")
    from ..compute.devices import gpu_python
    site = (Path(gpu_python()).parents[1] / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
    if site.is_dir() and str(site) not in sys.path[:1]:
        sys.path.insert(0, str(site))


def _detector():
    if not hasattr(_LOCAL, "sift"):
        import cv2
        from .image_analysis import _make_detector
        cv2.setNumThreads(1)
        engine = _make_detector()
        if engine is None or engine[0] != "SIFT":
            raise RuntimeError("SIFT is unavailable; the preparation lane needs it")
        from .image_analysis import _low_contrast_detector
        _LOCAL.sift, _LOCAL.cv2 = engine[1], cv2
        _LOCAL.low = _low_contrast_detector(cv2, "SIFT")
    return _LOCAL.sift, _LOCAL.cv2


def low_contrast_detector():
    """This thread's SIFT at the detector's lower contrast threshold."""
    _detector()
    return _LOCAL.low


_SESSION_SLOTS = iter(range(1 << 30))
PROVIDER_MODES = ("shipped", "tf32", "trt_fp32", "trt_fp16")
TRT_CACHE_ENV = "METASCIENCE_TRT_ENGINE_CACHE"


def _swap_in_fast_session(panel_detector, weights: str, mode: str) -> None:
    """Replace this thread's cached model session by a faster one.

    The shipped session sets `use_tf32: 0`, which is what the compute worker
    was qualified with. MEASURED 2026-11-21 on the RTX 5090, 120 pilot figures,
    one session, images/s with one thread and with four:
        shipped 39 / 94     tf32 97 / 192
        trt_fp32 137 / 135  trt_fp16 374 / 386
    Every faster mode moves raw scores, so a shard records its mode and a
    mode's panel decisions are compared with a `shipped` run before it is
    trusted (`tf32`: same panel count and types on 10,794 of 10,800 figures).
    The TensorRT modes need its libraries on LD_LIBRARY_PATH at process start
    (they are NOT in the qualified GPU runtime) and cache the built engine
    under $METASCIENCE_TRT_ENGINE_CACHE.
    """
    import onnxruntime as ort
    made = panel_detector._session(Path(weights))
    if made[0] is None:
        return                              # the shipped call reports why
    # `_session` returns a fresh tuple on creation and the cached one after,
    # so the entry is found by its session object, not by the tuple.
    key = next(k for k, v in panel_detector._SESSIONS.items() if v[0] is made[0])
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    device = int(made[1]["execution"]["device"].split(":")[1])
    providers: list = [("CUDAExecutionProvider", {"device_id": device}), "CPUExecutionProvider"]
    want = "CUDAExecutionProvider"
    if mode.startswith("trt_"):
        cache = os.environ.get(TRT_CACHE_ENV, "")
        if not cache:
            raise RuntimeError(f"{mode} needs ${TRT_CACHE_ENV} (a folder for the built engine)")
        Path(cache).mkdir(parents=True, exist_ok=True)
        providers.insert(0, ("TensorrtExecutionProvider", {
            "device_id": device, "trt_fp16_enable": mode == "trt_fp16",
            "trt_engine_cache_enable": True, "trt_engine_cache_path": cache,
            "trt_max_workspace_size": 8 << 30}))
        want = "TensorrtExecutionProvider"
    fast = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
    if fast.get_providers()[0] != want:
        raise RuntimeError(f"{mode} session selected {fast.get_providers()[0]}, not {want}")
    meta = dict(made[1], operator_placement={want: "not profiled"}, provider_mode=mode)
    panel_detector._SESSIONS[key] = (fast, meta)


def _learned_detect(weights: str, sessions: int = 1, provider_mode: str = "shipped") -> Callable:
    """The shipped detector over `sessions` model sessions shared by threads.

    Threads sharing one session queue behind each other.
    `panel_detector._session` caches by its thread-count setting, so giving a
    thread its own value there gives it its own session while every decision
    still comes from the shipped code. The value is onnxruntime's CPU thread
    count, which the all-CUDA graph does not use. Each session costs host
    memory (six of them passed a 10 GB cap), so the count is explicit.
    """
    from . import panel_detector
    if provider_mode not in PROVIDER_MODES:
        raise ValueError(f"unknown provider mode {provider_mode!r}")
    ready: set[int] = set()

    def detect(rgb):
        if not hasattr(_LOCAL, "slot"):
            with _SHARED_LOCK:
                _LOCAL.slot = next(_SESSION_SLOTS) % max(1, sessions) + 1
            panel_detector._ADMITTED_THREADS.set(_LOCAL.slot)
        if provider_mode != "shipped" and _LOCAL.slot not in ready:
            with _SHARED_LOCK:
                if _LOCAL.slot not in ready:
                    _swap_in_fast_session(panel_detector, weights, provider_mode)
                    ready.add(_LOCAL.slot)
        return panel_detector._detect_panels_impl(rgb, weights)
    return detect


def describe(gray: np.ndarray, sift, per_panel: int, low=None,
             on_text: Optional[Callable] = None) -> tuple[np.ndarray, np.ndarray, int]:
    """(descriptors uint8, xy float16, keypoints found), strongest first.

    `on_text(xy) -> bool mask` drops keypoints lying on text BEFORE the
    strongest `per_panel` are chosen, so the places text would have taken go to
    image content. `keypoints found` counts what is left after that.

    With `low` (SIFT at the lower contrast threshold), a panel that yields
    fewer than `_LOW_CONTRAST_MIN_KEYPOINTS` is detected again and the richer
    result kept: the within-paper detector's own rule (`image_analysis`,
    measured 2026-09-14) for faint stains and dark fields, applied as there
    AFTER the text exclusion. Without it a third of pilot blot panels and a
    fifth of microscopy panels had under 15 keypoints (2026-11-19).
    """
    def detect(detector):
        keys, desc = detector.detectAndCompute(gray, None)
        if desc is None or not len(keys):
            return [], None
        if on_text is not None:
            keep = ~np.asarray(on_text(np.float32([k.pt for k in keys])), bool)
            keys, desc = [k for k, ok in zip(keys, keep) if ok], desc[keep]
        return keys, desc

    keys, desc = detect(sift)
    if low is not None:
        from .image_analysis import _LOW_CONTRAST_MIN_KEYPOINTS
        if len(keys) < _LOW_CONTRAST_MIN_KEYPOINTS:
            keys2, desc2 = detect(low)
            if desc2 is not None and len(keys2) > len(keys):
                keys, desc = keys2, desc2
    if desc is None or not len(keys):
        return np.zeros((0, 128), np.uint8), np.zeros((0, 2), np.float16), 0
    order = np.argsort(-np.float64([k.response for k in keys]), kind="stable")[:per_panel]
    xy = np.float16([keys[i].pt for i in order])
    return np.clip(np.rint(desc[order]), 0, 255).astype(np.uint8), xy, len(keys)


def decode_figure(data: np.ndarray, cv2) -> tuple[Optional[np.ndarray], int, int, float]:
    """(BGR pixels or None, original width, original height, scale applied).

    A figure larger than `MAX_SIDE` is never decoded at full size: JPEG and PNG
    are decoded at 1/2, 1/4 or 1/8 straight from the file, then reduced to
    `MAX_SIDE` on the long side.
    """
    width = height = 0
    try:
        import io

        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None            # only the header is read here
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
    except Exception:  # an unreadable header: let OpenCV decide below
        pass
    flag = cv2.IMREAD_COLOR
    for factor, reduced in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                            (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if max(width, height) >= factor * MAX_SIDE:
            flag = reduced
            break
    bgr = cv2.imdecode(data, flag)
    if bgr is None:
        return None, width, height, 1.0
    if not width:
        height, width = bgr.shape[:2]
    if max(bgr.shape[:2]) > MAX_SIDE:
        ratio = MAX_SIDE / float(max(bgr.shape[:2]))
        bgr = cv2.resize(bgr, (max(1, round(bgr.shape[1] * ratio)), max(1, round(bgr.shape[0] * ratio))),
                         interpolation=cv2.INTER_AREA)
    return bgr, width, height, bgr.shape[1] / float(max(1, width))


def prepare_chunk(chunk_id: str, figures: list[dict], root: str, out_dir: str, *,
                  weights: str = "", per_panel: int = PER_PANEL, keep_pixels: bool = False,
                  sessions: int = 1, provider_mode: str = "shipped",
                  copy_model: str = "", low_contrast: bool = True, use_roles: bool = True,
                  use_kinds: bool = True,
                  probe_path: str = "", text_model: str = "", specialist_dir: str = "",
                  keep_blot_pixels: bool = True, read_burst: int = READ_BURST_BYTES,
                  splitter_engine: str = "", splitter_runtime: str = "",
                  detect: Optional[Callable] = None,
                  embed: Optional[Callable] = None, probe=None, text: Optional[Callable] = None,
                  specialists: Optional[dict] = None) -> dict:
    """Write `<out>/shards/<chunk_id>.npz` and `.json`; return the record.

    `read_burst` changes only WHEN files are read (see `READ_BURST_BYTES`),
    never what is written.

    `use_kinds` (with `use_roles`: both come from the one read of the article's
    XML) leaves out every figure of an article whose KIND is not searched
    (`corpus_article_kinds.EXCLUDED`: news, editorials, commentaries,
    corrections, protocols, preprints). It changes nothing about how a figure
    of any other article is prepared."""
    use_kinds = bool(use_kinds and use_roles)       # no XML read, no kind
    sift, cv2 = _detector()
    low = low_contrast_detector() if low_contrast else None
    if detect is None and splitter_engine:
        # The tile splitter (`corpus_splitter`) instead of the shipped one. The
        # two never share a process: each loads its own TensorRT release.
        with _SHARED_LOCK:
            if ("splitter", splitter_engine) not in _SHARED:
                from .corpus_splitter import Detector
                _SHARED[("splitter", splitter_engine)] = Detector(splitter_engine, splitter_runtime)
            detect = _SHARED[("splitter", splitter_engine)]
    if detect is None:
        with _SHARED_LOCK:
            if ("detect", weights) not in _SHARED:
                _SHARED[("detect", weights)] = _learned_detect(weights, sessions, provider_mode)
            detect = _SHARED[("detect", weights)]
    if embed is None and copy_model:
        with _SHARED_LOCK:
            if ("embed", copy_model) not in _SHARED:
                from .copy_descriptor import Descriptor
                _SHARED[("embed", copy_model)] = Descriptor(copy_model)
            embed = _SHARED[("embed", copy_model)]
    if probe is None and probe_path and embed is not None:
        with _SHARED_LOCK:
            if ("probe", probe_path) not in _SHARED:
                from .copy_descriptor import NonPhotoProbe
                _SHARED[("probe", probe_path)] = NonPhotoProbe(probe_path, embed.sha256)
            probe = _SHARED[("probe", probe_path)]
    if text is None and text_model:
        with _SHARED_LOCK:
            if ("text", text_model) not in _SHARED:
                _SHARED[("text", text_model)] = text_boxes.TextDetector(text_model)
            text = _SHARED[("text", text_model)]
    if specialists is None and specialist_dir:
        # One model per image type, IN ADDITION to the general descriptor
        # (`specialist_descriptors`): {splitter class: callable}.
        from . import specialist_descriptors as sd
        with _SHARED_LOCK:
            if ("specialists", specialist_dir) not in _SHARED:
                _SHARED[("specialists", specialist_dir)] = {
                    spec["panel_class"]: sd.Specialist(name, sd.discover(name, specialist_dir))
                    for name, spec in sd.SPECS.items()}
            specialists = _SHARED[("specialists", specialist_dir)]
    specialists = specialists or {}
    special_wait: dict = {c: [] for c in specialists}      # class -> [(panel position, pixels)]
    special_rows: dict = {c: [] for c in specialists}      # class -> [(panel position, row)]
    out = Path(out_dir) / "shards"
    out.mkdir(parents=True, exist_ok=True)
    seconds = Counter()

    def flush_special(cls_):
        waiting = special_wait[cls_]
        if waiting:
            t_special = time.perf_counter()
            rows_ = specialists[cls_]([c for _, c in waiting])
            seconds["specialist_descriptors"] += time.perf_counter() - t_special
            special_rows[cls_] += [(pos, row_) for (pos, _), row_ in zip(waiting, rows_)]
            waiting.clear()
    t_boxes: list = []          # per figure: text boxes in the FIGURE's frame
    t_scores: list = []
    crops: list = []            # (panel position, pixels) awaiting a batch
    emb_rows: list = []         # one descriptor row per kept panel, in order
    p_nonphoto: list = []       # probe score per kept panel; -1 = not asked

    def embed_now(images):
        t_embed = time.perf_counter()
        rows_ = embed(images)
        seconds["copy_descriptor"] += time.perf_counter() - t_embed
        return rows_

    def flush_crops():
        if crops:
            for (pos, _), row_ in zip(crops, embed_now([c for _, c in crops])):
                emb_rows[pos] = row_
            crops.clear()
    counts = Counter()
    by_class = Counter()
    rows: list[dict] = []
    p_fig, p_box, p_cls, p_conf, p_nkp, p_sha = [], [], [], [], [], []
    descs, pts, jpgs = [], [], []
    class_names: list[str] = []
    model_id = ""
    roles_cache: dict = {}
    kinds_cache: dict = {}      # article -> (kind, basis), from the same XML read
    by_role = Counter()
    by_kind = Counter()
    fetched: dict = {}          # figure index -> file bytes, or the OSError
    fetch_end = 0               # figures before this index have been read

    def fetch(start: int) -> None:
        """Read figures[start:] (and each article's XML), in key order, until
        `read_burst` bytes are held. One reader at a time: see READ_BURST_BYTES.
        A figure its XML role or its article's kind withholds is not read
        at all."""
        nonlocal fetch_end
        t_wait = time.perf_counter()
        with _read_lock(out_dir if read_burst else None):
            t_read = time.perf_counter()
            seconds["read_wait"] += t_read - t_wait
            held, j, xml = 0, start, 0.0
            while j < len(figures) and (j == start or held < read_burst):
                key = figures[j]["key"]
                j += 1
                if use_roles:
                    article = key.split("/", 1)[0]
                    if article not in roles_cache:
                        t_xml = time.perf_counter()
                        roles, kind, basis = corpus_article_kinds.read_article(
                            article_dir(Path(root), article), article)
                        roles_cache[article], kinds_cache[article] = roles, (kind, basis)
                        xml += time.perf_counter() - t_xml
                    if use_kinds and kinds_cache[article][0] in corpus_article_kinds.EXCLUDED:
                        continue
                    if corpus_roles.role_of(roles_cache[article], key) in corpus_roles.NOT_SEARCHED:
                        continue
                try:
                    fetched[j - 1] = figure_path(Path(root), key).read_bytes()
                    held += len(fetched[j - 1])
                except OSError as exc:
                    fetched[j - 1] = exc
            fetch_end = j
            seconds["xml_roles"] += xml
            seconds["read"] += time.perf_counter() - t_read - xml

    for index, fig in enumerate(figures):
        if index >= fetch_end:
            fetch(index)
        row = {"key": fig["key"], "md5": fig.get("md5"), "status": "ok"}
        rows.append(row)
        t_boxes.append(np.zeros((0, 4), np.float32))
        t_scores.append(np.zeros(0, np.float32))
        if use_roles:
            # What the article's own XML says this image is. Tables, equations
            # and scanned pages are images too, and their text matches other
            # text; they are counted by name and not searched. A file the XML
            # does not name, or an article without readable XML, is KEPT.
            article = fig["key"].split("/", 1)[0]
            row["role"] = corpus_roles.role_of(roles_cache[article], fig["key"])
            by_role[row["role"]] += 1
            if use_kinds:
                # What KIND of article this is. A news item, editorial,
                # commentary, correction notice, protocol or preprint repeats
                # another article's figure by design: not a re-use question,
                # so none of its figures is read. Counted by kind, and every
                # row says which kind its article is and what said so.
                row["article_kind"], row["article_kind_basis"] = kinds_cache[article]
                by_kind[row["article_kind"]] += 1
                if row["article_kind"] in corpus_article_kinds.EXCLUDED:
                    row["status"] = f"not_searched:article_{row['article_kind']}"
                    counts["not_searched"] += 1
                    counts[f"not_searched_article_{row['article_kind']}"] += 1
                    continue
            if row["role"] in corpus_roles.NOT_SEARCHED:
                row["status"] = f"not_searched:{row['role']}"
                counts["not_searched"] += 1
                continue
        raw = fetched.pop(index)
        if isinstance(raw, OSError):
            row["status"] = f"unreadable:{type(raw).__name__}"
            counts[row["status"].split(":")[0]] += 1
            continue
        t = time.perf_counter()
        bgr, full_w, full_h, scale = decode_figure(np.frombuffer(raw, np.uint8), cv2)
        del raw
        seconds["decode"] += time.perf_counter() - t
        if bgr is None:
            row["status"] = "undecodable"
            counts["undecodable"] += 1
            continue
        h, w = bgr.shape[:2]
        row["width"], row["height"] = full_w, full_h
        if scale < 0.999:
            row["scale"] = round(scale, 5)
            counts["figures_reduced"] += 1
        if min(h, w) < MIN_SIDE:
            row["status"] = "too_small"
            counts["too_small"] += 1
            continue
        t = time.perf_counter()
        result = detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        seconds["detect"] += time.perf_counter() - t
        if result.get("unavailable"):
            # Never a clean figure: stop the chunk so it is retried, not sealed.
            raise RuntimeError(f"panel detector unavailable: {result.get('reason')}")
        class_names = result.get("class_names") or class_names
        model_id = result.get("model_id") or model_id
        boxes = result.get("boxes") or []
        classes = result.get("classes") or []
        confs = result.get("confidences") or []
        typed = len(classes) == len(boxes)
        row["boxes"] = len(boxes)
        row["uncertain"] = bool(result.get("segmentation_uncertain"))
        counts["figures_ok"] += 1
        counts["figures_uncertain"] += row["uncertain"]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if text is not None:
            t = time.perf_counter()
            t_boxes[index], t_scores[index] = text(bgr)
            seconds["text_boxes"] += time.perf_counter() - t
            counts["figures_with_text"] += len(t_boxes[index]) > 0
            counts["text_boxes"] += len(t_boxes[index])
        t = time.perf_counter()
        for i, (r0, c0, r1, c1) in enumerate(boxes):
            cls = classes[i] if typed else ""
            by_class[cls or "untyped"] += 1
            if cls == EXCLUDED_CLASS:
                counts["panels_withheld_graphs"] += 1
                continue
            crop = np.ascontiguousarray(bgr[r0:r1, c0:c1])
            if crop.size == 0:
                counts["panels_empty_box"] += 1
                continue
            # An UNTYPED panel is a whole figure the splitter found nothing in:
            # mostly charts, diagrams and tables. Ask the probe before spending
            # keypoints on it. A flagged panel stays in the shard with its
            # copy descriptor and score, and carries no keypoints.
            score, row_now = -1.0, None
            if probe is not None and not cls:
                row_now = embed_now([crop])[0]
                score = float(probe.scores(row_now[None])[0])
            if score >= 0 and score >= probe.threshold:
                d, xy, found = np.zeros((0, 128), np.uint8), np.zeros((0, 2), np.float16), 0
                counts["panels_nonphoto_no_keypoints"] += 1
            else:
                mask = None
                if len(t_boxes[index]):
                    # A box covering much of a TYPED panel is image content
                    # boxed whole, not text; on an untyped whole figure a
                    # large text box is what a text page looks like.
                    def mask(xy_, panel=(r0, c0, r1, c1), figure_boxes=t_boxes[index], typed_=bool(cls)):
                        return text_boxes.on_text(
                            xy_, figure_boxes, panel=panel,
                            max_share=text_boxes.MAX_PANEL_SHARE if typed_ else None)
                d, xy, found = describe(np.ascontiguousarray(gray[r0:r1, c0:c1]), sift, per_panel, low, mask)
                counts["panels_without_keypoints"] += len(d) == 0
            p_nonphoto.append(score)
            p_fig.append(index)
            p_box.append((r0, c0, r1, c1))
            p_cls.append(class_names.index(cls) if cls in class_names else -1)
            p_conf.append(float(confs[i]) if typed and i < len(confs) else 0.0)
            p_nkp.append(found)
            p_sha.append(np.frombuffer(hashlib.sha256(
                repr(crop.shape).encode() + crop.tobytes()).digest(), np.uint8))
            descs.append(d)
            pts.append(xy)
            if embed is not None:
                emb_rows.append(row_now)
                if row_now is None:
                    crops.append((len(emb_rows) - 1, crop))
                    if len(crops) >= 64:
                        flush_crops()
            if cls in specialists:
                special_wait[cls].append((len(p_fig) - 1, crop))
                counts[f"specialist_{cls}"] += 1
                if len(special_wait[cls]) >= 64:
                    flush_special(cls)
            # Blot panels keep their pixels (about 5 KB each): blot models can
            # then be run or re-run without reading the figures again.
            if keep_pixels or (keep_blot_pixels and cls == BLOT_CLASS):
                ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, PIXEL_JPEG_QUALITY])
                jpgs.append(buf.ravel() if ok else np.zeros(0, np.uint8))
                counts["panels_with_pixels"] += 1
            elif keep_blot_pixels:
                jpgs.append(np.zeros(0, np.uint8))
            counts["panels"] += 1
            counts["descriptors"] += len(d)
        seconds["describe"] += time.perf_counter() - t

    def offsets(parts):
        return np.cumsum([0] + [len(p) for p in parts]).astype(np.int64)

    arrays = {
        "panel_fig": np.int32(p_fig), "panel_box": np.int32(p_box).reshape(-1, 4),
        "panel_cls": np.int8(p_cls), "panel_conf": np.float16(p_conf),
        "panel_keypoints": np.int32(p_nkp),
        "panel_sha256": np.stack(p_sha) if p_sha else np.zeros((0, 32), np.uint8),
        "desc_start": offsets(descs),
        "desc": np.concatenate(descs) if descs else np.zeros((0, 128), np.uint8),
        "xy": np.concatenate(pts) if pts else np.zeros((0, 2), np.float16),
    }
    if embed is not None:
        flush_crops()
        if len(emb_rows) != len(p_fig) or any(r is None for r in emb_rows):
            raise RuntimeError("copy descriptors do not line up with the panels")
        arrays["copy_descriptor"] = (np.stack(emb_rows).astype(np.float16) if emb_rows
                                     else np.zeros((0, 0), np.float16))
    if probe is not None:
        arrays["panel_nonphoto"] = np.float16(p_nonphoto)
    if text is not None:
        arrays["text_box_start"] = offsets(t_boxes)
        arrays["text_box"] = np.concatenate(t_boxes).astype(np.float32).reshape(-1, 4)
        arrays["text_score"] = np.concatenate(t_scores).astype(np.float16)
    for cls_ in specialists:
        flush_special(cls_)
        done_ = sorted(special_rows[cls_], key=lambda item: item[0])
        key_ = cls_.lower().replace(" ", "_")
        arrays[f"specialist_{key_}_panel"] = np.int32([pos for pos, _ in done_])
        arrays[f"specialist_{key_}"] = (np.stack([row_ for _, row_ in done_]).astype(np.float16)
                                        if done_ else np.zeros((0, 0), np.float16))
    if keep_pixels or keep_blot_pixels:
        arrays["jpg_start"] = offsets(jpgs)
        arrays["jpg"] = np.concatenate(jpgs) if jpgs else np.zeros(0, np.uint8)
    tmp = out / f".{chunk_id}.{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(out / f"{chunk_id}.npz")
    record = {
        "version": VERSION, "chunk": chunk_id, "figures": rows, "counts": dict(counts),
        "panels_by_class": dict(by_class), "class_names": class_names, "model_id": model_id,
        "figures_by_role": dict(by_role), "xml_roles": bool(use_roles),
        "figures_by_article_kind": dict(by_kind),
        "article_kinds": corpus_article_kinds.VERSION if use_kinds else None,
        "per_panel": per_panel,
        "keep_pixels": "all" if keep_pixels else ("blots" if keep_blot_pixels else "none"),
        "specialists": {c: (f.identity() if hasattr(f, "identity") else "supplied")
                        for c, f in specialists.items()},
        "text_masks": (text.identity() if hasattr(text, "identity")
                       else ("supplied" if text is not None else "none")),
        "provider_mode": provider_mode, "low_contrast_keypoints": bool(low_contrast),
        "nonphoto_probe": probe.identity() if hasattr(probe, "identity") else (
            "supplied" if probe is not None else None),
        "copy_descriptor": (embed.identity() if hasattr(embed, "identity")
                            else ("supplied" if embed is not None else None)),
        "seconds": {k: round(v, 3) for k, v in seconds.items()},
        "npz_bytes": (out / f"{chunk_id}.npz").stat().st_size,
    }
    if hasattr(detect, "identity"):
        record["splitter"] = detect.identity()
        record["provider_mode"] = "native_tensorrt"
    tmp = out / f".{chunk_id}.{os.getpid()}.json"
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(out / f"{chunk_id}.json")      # the json seals the chunk
    return {k: v for k, v in record.items() if k != "figures"}


def _run_chunk(args) -> dict:
    chunk_id, figures, root, out_dir, options = args
    return prepare_chunk(chunk_id, figures, root, out_dir, **options)


#: Sealed-record fields that say HOW a chunk was prepared. A resumed run does
#: not redo a chunk sealed under other settings; `summarize` names any field
#: whose value differs between chunks, with the number of chunks per value.
SETTINGS_FIELDS = ("version", "model_id", "splitter", "provider_mode", "per_panel", "keep_pixels",
                   "low_contrast_keypoints", "xml_roles", "article_kinds", "copy_descriptor",
                   "nonphoto_probe", "specialists", "text_masks")


def summarize(out_dir: Path, wall_seconds: Optional[float] = None,
              resume: Optional[dict] = None) -> dict:
    counts, by_class, seconds = Counter(), Counter(), Counter()
    status, by_role, by_kind = Counter(), Counter(), Counter()
    masks: list = []
    settings: dict[str, Counter] = {field: Counter() for field in SETTINGS_FIELDS}
    sealed_keys: Counter = Counter()
    chunks = npz = 0
    for path in sorted((Path(out_dir) / "shards").glob("*.json")):
        if path.name.startswith("."):
            continue        # a killed process's unsealed temporary file
        rec = json.loads(path.read_text())
        chunks += 1
        npz += rec["npz_bytes"]
        counts.update(rec["counts"])
        by_class.update(rec["panels_by_class"])
        by_role.update(rec.get("figures_by_role") or {})
        if rec.get("article_kinds"):
            by_kind.update(rec.get("figures_by_article_kind") or {})
        else:       # sealed before kinds were read, or with them off: never "research"
            by_kind["not_recorded"] += len(rec["figures"])
        if rec.get("text_masks", "none") != "none" and rec["text_masks"] not in masks:
            masks.append(rec["text_masks"])
        seconds.update(rec["seconds"])
        status.update(f["status"].split(":")[0] for f in rec["figures"])
        sealed_keys.update(f["key"] for f in rec["figures"])
        for field in SETTINGS_FIELDS:
            if rec.get(field) != "":    # "" = not recorded (no figure reached the model)
                settings[field][json.dumps(rec.get(field), sort_keys=True)] += 1
    figures = sum(status.values())
    text_masks = "none" if not masks else (masks[0] if len(masks) == 1 else {"mixed": masks})
    summary = {
        "version": VERSION, "chunks": chunks, "figures": figures, "figure_status": dict(status),
        "counts": dict(counts), "panels_detected_by_class": dict(by_class),
        "figures_by_role": dict(by_role), "figures_by_article_kind": dict(by_kind),
        "cpu_seconds_by_stage": {k: round(v, 1) for k, v in seconds.items()},
        "npz_bytes": npz, "text_masks": text_masks,
        # A key sealed in more than one chunk: its file changed (new md5) and
        # was prepared again. The earlier record is stale; readers must take
        # the record whose md5 the mirror's manifest names now.
        "figures_sealed_more_than_once": sum(1 for n in sealed_keys.values() if n > 1),
        "mixed_settings": {field: dict(values)
                           for field, values in settings.items() if len(values) > 1},
    }
    if resume is not None:
        summary["resume"] = dict(resume)
    ok = counts.get("figures_ok", 0)
    if ok:
        summary["per_figure"] = {
            "panels_detected": round(sum(by_class.values()) / ok, 3),
            "panels_kept": round(counts.get("panels", 0) / ok, 3),
            "descriptors": round(counts.get("descriptors", 0) / ok, 1),
            "npz_bytes": round(npz / ok)}
    if wall_seconds:
        summary["wall_seconds"] = round(wall_seconds, 1)
        summary["figures_per_second"] = round(figures / wall_seconds, 1)
    (Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run(root: Path, out_dir: Path, figures: Optional[list[dict]] = None, *, weights: str,
        workers: int = 4, per_panel: int = PER_PANEL, keep_pixels: bool = False, chunk: int = CHUNK,
        sessions: int = 1, provider_mode: str = "shipped", copy_model: str = "",
        low_contrast: bool = True, use_roles: bool = True, use_kinds: bool = True,
        probe_path: str = "",
        text_model: str = "", specialist_dir: str = "", keep_blot_pixels: bool = True,
        read_burst: int = READ_BURST_BYTES, splitter_engine: str = "", splitter_runtime: str = "",
        detect: Optional[Callable] = None, embed: Optional[Callable] = None,
        probe=None, text: Optional[Callable] = None, specialists: Optional[dict] = None,
        chunks=None, progress=None) -> dict:
    """Prepare `figures` (cut into chunks here) or an iterable of
    (chunk id, figures) such as `corpus_chunks`. Chunks are submitted a few at
    a time, so a whole-corpus iterable is never held in memory.

    RESUME IS BY FIGURE. A chunk id `<folder>-<n>` is a positional slice, so
    after new downloads the same id names other figures. Every figure of a
    planned chunk is looked up among the records sealed for its folder (its
    group; a sample's `c<n>` chunk is its own group) by key AND md5:
    - all found: the chunk is skipped;
    - none found and the id is unsealed: the chunk is prepared under its id;
    - otherwise only the missing or changed figures are prepared, as
      `<id>+<digest of those figures>` (the same figures always get the same
      id, so a stopped top-up resumes too).
    The counts are in the summary's `resume` block. A changed file leaves its
    earlier record behind (`figures_sealed_more_than_once`)."""
    out_dir = Path(out_dir)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    options = dict(weights=weights, per_panel=per_panel, keep_pixels=keep_pixels,
                   sessions=sessions, provider_mode=provider_mode, copy_model=copy_model,
                   low_contrast=low_contrast, use_roles=use_roles, use_kinds=use_kinds,
                   probe_path=probe_path, text_model=text_model, specialist_dir=specialist_dir,
                   keep_blot_pixels=keep_blot_pixels, read_burst=read_burst)
    if splitter_engine:
        options.update(splitter_engine=splitter_engine, splitter_runtime=splitter_runtime)
    if chunks is None:
        figures = figures or []
        chunks = ((f"c{start // chunk:07d}", figures[start:start + chunk])
                  for start in range(0, len(figures), chunk))

    resume: Counter = Counter()
    sealed_by_group: dict[str, dict] = {}

    def group_of(chunk_id: str) -> str:
        """`PMC1000-0003` and its top-ups `PMC1000-0003+<digest>` belong to the
        folder `PMC1000`; a sample's `c0000003` (and its top-ups) to itself."""
        base = chunk_id.split("+", 1)[0]
        folder, dash, _ = base.rpartition("-")
        return folder if dash else base

    # One listing of the sealed chunks, not one glob per folder: the full
    # corpus seals thousands of chunks across thousands of folders.
    sealed_names: dict[str, list[str]] = {}
    for name in sorted(os.listdir(out_dir / "shards")):
        if name.endswith(".json") and not name.startswith("."):
            sealed_names.setdefault(group_of(name[:-len(".json")]), []).append(name)

    def sealed(group: str) -> dict:
        """{key: md5} of every figure sealed in this group's chunks. Chunks
        arrive folder after folder, so only the latest groups are kept: the
        whole corpus's keys would not fit beside the model."""
        if group not in sealed_by_group:
            if len(sealed_by_group) >= 4:
                sealed_by_group.pop(next(iter(sealed_by_group)))
            found: dict = {}
            for name in sealed_names.get(group, ()):
                for row in json.loads((out_dir / "shards" / name).read_text())["figures"]:
                    found[row["key"]] = row.get("md5")
            sealed_by_group[group] = found
        return sealed_by_group[group]

    def jobs():
        for chunk_id, part in chunks:
            if not part:
                continue
            known = sealed(group_of(chunk_id))
            todo = [f for f in part if f["key"] not in known
                    or known[f["key"]] != f.get("md5")]
            if not todo:
                resume["chunks_already_sealed"] += 1
                continue
            id_sealed = (out_dir / "shards" / f"{chunk_id}.json").exists()
            if len(todo) == len(part) and not id_sealed:
                yield (chunk_id, part, str(root), str(out_dir), options)
                continue
            changed = sum(1 for f in todo if f["key"] in known)
            resume["figures_topped_up"] += len(todo)
            resume["figures_changed_since_sealed"] += changed
            resume["chunks_topped_up"] += 1
            digest = hashlib.sha256("".join(
                f"{f['key']}\t{f.get('md5')}\n" for f in todo).encode()).hexdigest()[:12]
            yield (f"{chunk_id}+{digest}", todo, str(root), str(out_dir), options)

    started = time.time()
    done = figures_done = 0
    if workers <= 0 or detect is not None:
        for job in jobs():
            prepare_chunk(job[0], job[1], job[2], job[3], detect=detect, embed=embed, probe=probe,
                          text=text, specialists=specialists, **options)
            done += 1
    else:
        # THREADS in one process, never a process per GPU stream: each process
        # carries its own torch + CUDA + model (3.7 GB resident, MEASURED
        # 2026-11-19), and eight of them on a 62 GB desktop with swap already
        # full sent it into swap and the OOM killer into other people's work.
        # One process holds the model once; OpenCV and onnxruntime release the
        # GIL, so threads still run in parallel.
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        pool = None
        pending: dict = {}

        def collect(finished):
            nonlocal done, figures_done
            for future in finished:
                figures_done += pending.pop(future)
                future.result()
                done += 1
                if progress and done % 10 == 0:
                    progress(f"{done} chunks, {figures_done:,} figures, "
                             f"{figures_done / (time.time() - started):.0f} figures/s")

        try:
            for job in jobs():
                if pool is None:
                    _use_gpu_runtime()
                    pool = ThreadPoolExecutor(workers)
                pending[pool.submit(_run_chunk, job)] = len(job[1])
                if len(pending) >= 2 * workers:
                    collect(wait(pending, return_when=FIRST_COMPLETED).done)
            while pending:
                collect(wait(pending, return_when=FIRST_COMPLETED).done)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
    return summarize(out_dir, (time.time() - started) if done else None, resume)


def main(argv: Optional[Iterable[str]] = None) -> int:
    from . import model_store
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="the PMC OA mirror root")
    parser.add_argument("out", type=Path)
    parser.add_argument("--articles", type=int, default=0, help="articles to sample (a pilot)")
    parser.add_argument("--all", action="store_true",
                        help="every figure of the mirror, folder by folder (resumable)")
    parser.add_argument("--folders", type=int, default=0,
                        help="with --all: only this many whole shard folders, drawn with --seed")
    parser.add_argument("--shard", default="0/1",
                        help="with --all: i/n takes every n-th folder from the i-th, for n processes")
    parser.add_argument("--read-burst-mb", type=int, default=READ_BURST_BYTES >> 20,
                        help="megabytes of figure files read in one burst by one reader at a "
                             "time (hard drive); 0 reads each file when needed, with no lock")
    parser.add_argument("--chunk", type=int, default=0,
                        help="figures per shard (default 400 for a sample, 1000 with --all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sessions", type=int, default=1, help="model sessions on the GPU")
    # trt_fp16 by default (Dan, 2026-11-21). Against `shipped` on 12,000 pilot
    # figures: 9,957 identical, 2,008 with boxes nudged, 35 (0.29%) with a
    # panel count, chart call or type changed. `tf32` (Dan, 2026-11-19): 6 of
    # 10,800. Each shard records its mode. Use scripts/corpus_prep_run.sh,
    # which sets the TensorRT paths and the memory cap.
    parser.add_argument("--provider-mode", choices=PROVIDER_MODES, default="trt_fp16")
    parser.add_argument("--splitter-engine", default="",
                        help="use the tile splitter (corpus_splitter): its native TensorRT engine. "
                             "Without it the shipped splitter runs in --provider-mode")
    parser.add_argument("--splitter-runtime", default="",
                        help="folder holding tensorrt_bindings for --splitter-engine "
                             "(default: $METASCIENCE_SPLITTER_RUNTIME)")
    parser.add_argument("--limit-figures", type=int, default=0)
    parser.add_argument("--per-panel", type=int, default=PER_PANEL)
    parser.add_argument("--keep-pixels", action="store_true")
    parser.add_argument("--shared-files", type=Path, default=None,
                        help="stage 0 shared_files.tsv.gz; its shared marks are withheld")
    parser.add_argument("--manifest-list", type=Path, default=None,
                        help="cache file for the list of shard manifests")
    parser.add_argument("--panel-detector-onnx", default=None)
    parser.add_argument("--copy-descriptor", default=None, help="TorchScript copy-detection model")
    parser.add_argument("--specialist-dir", default=None,
                        help="folder with the blot and microscopy embedder checkpoints")
    parser.add_argument("--no-specialists", action="store_true",
                        help="general copy descriptor only, no type-routed fingerprints")
    parser.add_argument("--no-blot-pixels", action="store_true",
                        help="do not keep the pixels of blot panels")
    parser.add_argument("--text-detector-onnx", default=None, help="fast text detector (text_boxes)")
    parser.add_argument("--no-text-mask", action="store_true",
                        help="take keypoints on text too (shards record text_masks: none)")
    parser.add_argument("--nonphoto-probe", default=None,
                        help="probe file (default: nonphoto_probe.npz beside the copy descriptor)")
    parser.add_argument("--no-nonphoto-probe", action="store_true",
                        help="give untyped panels keypoints whatever they show")
    parser.add_argument("--no-xml-roles", action="store_true",
                        help="search every image, including tables, equations and scanned pages")
    parser.add_argument("--no-article-kinds", action="store_true",
                        help="search every KIND of article, including news items, editorials, "
                             "commentaries, corrections, protocols and preprints (--no-xml-roles "
                             "reads no XML, so it turns this off too)")
    parser.add_argument("--no-low-contrast", action="store_true",
                        help="do not re-detect keypoints on panels with few of them")
    parser.add_argument("--no-copy-descriptor", action="store_true",
                        help="write shards without the whole-panel descriptor")
    args = parser.parse_args(list(argv) if argv is not None else None)
    weights, note = model_store.discover_panel_detector_onnx(args.panel_detector_onnx)
    if weights is None:
        print(f"refusing to run without the learned panel detector: {note}", file=sys.stderr)
        return 2
    copy_model = ""
    if not args.no_copy_descriptor:
        from . import copy_descriptor
        found, why = copy_descriptor.discover(args.copy_descriptor)
        if found is None or not found.is_file():
            print(f"refusing to run without the copy descriptor ({why or found}); pass "
                  "--no-copy-descriptor to prepare keypoints only", file=sys.stderr)
            return 2
        copy_model = str(found)
    probe_path = ""
    if copy_model and not args.no_nonphoto_probe:
        from . import copy_descriptor
        probe_file = copy_descriptor.discover_probe(Path(copy_model), args.nonphoto_probe)
        if probe_file is None or not probe_file.is_file():
            print("refusing to run without the not-a-photograph probe (train it with "
                  "scripts/train_nonphoto_probe.py, or pass --no-nonphoto-probe)", file=sys.stderr)
            return 2
        probe_path = str(probe_file)
    specialist_dir = ""
    if not args.no_specialists:
        from . import specialist_descriptors as sd
        folder = Path(args.specialist_dir).expanduser() if args.specialist_dir else sd.model_dir()
        missing = [spec["file"] for name, spec in sd.SPECS.items() if sd.discover(name, folder) is None]
        if missing:
            print(f"refusing to run without the type-routed fingerprints: {folder} lacks "
                  f"{', '.join(missing)}; pass --no-specialists for the general descriptor only",
                  file=sys.stderr)
            return 2
        specialist_dir = str(folder)
    text_model = ""
    if not args.no_text_mask:
        found_text, why_text = text_boxes.discover(args.text_detector_onnx)
        if found_text is None or not found_text.is_file():
            print(f"refusing to run without the text detector ({why_text or found_text}); pass "
                  "--no-text-mask to take keypoints on text as well", file=sys.stderr)
            return 2
        text_model = str(found_text)
    args.out.mkdir(parents=True, exist_ok=True)
    if bool(args.articles) == bool(args.all):
        print("give exactly one of --articles N or --all", file=sys.stderr)
        return 2
    common = dict(weights=str(weights), workers=args.workers, per_panel=args.per_panel,
                  keep_pixels=args.keep_pixels, sessions=args.sessions,
                  provider_mode=args.provider_mode, copy_model=copy_model,
                  low_contrast=not args.no_low_contrast, use_roles=not args.no_xml_roles,
                  use_kinds=not args.no_article_kinds,
                  probe_path=probe_path, text_model=text_model, specialist_dir=specialist_dir,
                  keep_blot_pixels=not args.no_blot_pixels,
                  read_burst=args.read_burst_mb << 20,
                  splitter_engine=args.splitter_engine, splitter_runtime=args.splitter_runtime,
                  progress=lambda m: print(m, file=sys.stderr, flush=True))
    marks = frozenset(load_marks(args.shared_files))
    if args.all:
        counters: Counter = Counter()
        summary = run(args.root, args.out, chunk=args.chunk or 1000,
                      chunks=corpus_chunks(args.root, chunk=args.chunk or 1000, marks=marks,
                                           manifest_list=args.manifest_list, counters=counters,
                                           folders=args.folders, seed=args.seed,
                                           shard=tuple(int(v) for v in args.shard.split("/"))),
                      **common)
        sample = {"all": True, "folders": args.folders or "all", "seed": args.seed,
                  "shard": args.shard, **counters}
    else:
        selection = args.out / "selection.json"
        if selection.exists():
            saved = json.loads(selection.read_text())
            figures, sample = saved["figures"], saved["sample"]
        else:
            figures, sample = sample_figures(args.root, args.articles, seed=args.seed, marks=marks,
                                             manifest_list=args.manifest_list)
            selection.write_text(json.dumps({"sample": sample, "figures": figures}) + "\n")
        if args.limit_figures:
            figures = figures[:args.limit_figures]
        print(json.dumps(sample), file=sys.stderr, flush=True)
        summary = run(args.root, args.out, figures, chunk=args.chunk or CHUNK, **common)
    summary["sample"] = sample
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
