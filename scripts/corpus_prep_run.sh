#!/bin/sh
# Run the corpus preparation lane the only way it may run on this desktop:
# ONE process, hard memory cap, no swap, low priority, TensorRT paths set.
# (2026-11-19: eight uncapped worker processes exhausted memory and the OOM
# watchdog killed Zoom, Chrome and another session's job.)
#
#   scripts/corpus_prep_run.sh MIRROR OUT --articles N [lane options]
#
# TensorRT lives in its own environment, never in the qualified GPU runtime:
#   python -m venv --system-site-packages $TRT_ENV
#   $TRT_ENV/bin/python -m pip install --extra-index-url https://pypi.nvidia.com \
#       tensorrt-cu12-libs==10.14.1.48.post1
set -eu
PY=${METASCIENCE_PYTHON:-$(command -v python)}
TRT_ENV=${METASCIENCE_TRT_ENV:-$HOME/.cache/metascience/compute/trt-experiment}
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
TRT_LIB=$(find "$TRT_ENV" -name 'libnvinfer.so.10' -print -quit)
TRT_LIBS=${TRT_LIB%/*}
[ -d "$TRT_LIBS" ] || { echo "TensorRT libraries not found under $TRT_ENV" >&2; exit 2; }
OUT=$2
mkdir -p "$OUT"
exec systemd-run --user --scope -q \
    -p MemoryHigh="${METASCIENCE_PREP_MEMORY_HIGH:-10G}" \
    -p MemoryMax="${METASCIENCE_PREP_MEMORY_MAX:-12G}" -p MemorySwapMax=0 \
    -E LD_LIBRARY_PATH="$TRT_LIBS:$SITE/nvidia/cudnn/lib:$SITE/torch/lib" \
    -E METASCIENCE_TRT_ENGINE_CACHE="${METASCIENCE_TRT_ENGINE_CACHE:-$(dirname "$OUT")/trt_cache}" \
    -E MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}" -E METASCIENCE_FREEZE=0 -E METASCIENCE_CUDA_WAIT="${METASCIENCE_CUDA_WAIT:-}" \
    nice -n 15 "$PY" -m metascience_observatory_image_analysis.image_forensics.corpus_prep "$@"
