#!/usr/bin/env bash
# Single-paper deep dive: fetch a DOI into its own folder, then run the image
# sweep on it (free; no AI screening, no adjudication).
#
#   scripts/deep_dive.sh [--no-clone] <DOI> [<DOI> ...]
#
# Root: $DEEPER_DIVES, default ~/forensic_metascience_papers/deeper_dives.
# Fetch: PDF + JATS XML, supplementary files, publisher figure images
#   (fetchpdf --make-subfolder -> <root>/<safe_doi>/). An existing folder only
#   gains supplements (--on-existing supplement); nothing is re-downloaded.
# Sweep: the flags of the 2026-12-02 canlet deep dive, so every paper under the
#   root shares one sweep id and stamp: learned splitter (auto), supplements,
#   RootSIFT+G2NN, hi-res renditions, and the intra-panel clone search
#   behind the clone_gate_v3 experiment. --no-clone drops the clone search
#   (a different stamp and sweep id). Per-paper limit: $DEEP_DIVE_TIMEOUT
#   seconds (default 10800). $DEEP_DIVE_CLONE_ENGINE picks the engine:
#   hybrid_fast (default since 2026-12-03; hybrid's search cut to what the
#   gate keeps -- median 18 s/panel vs 33 s for hybrid and 11 s for
#   hybrid_core on 139 benchmark panels, recall NOT yet scored), hybrid, or
#   hybrid_core (omits the template and multiscale proposals; measured
#   gated recall 71 vs 88 of 95 BioFors positives for hybrid, 2026-10-24).
#   Changing the engine changes the stamp and sweep id.
# Review: imports into the local review webapp as project $DEEPER_DIVES_PROJECT
#   (default: the root's folder name, "deeper_dives").
set -euo pipefail

ROOT="${DEEPER_DIVES:-$HOME/forensic_metascience_papers/deeper_dives}"
PY="${METASCIENCE_PYTHON:-python}"
clone=1
dois=()
for a in "$@"; do
  case "$a" in
    --no-clone) clone=0 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) dois+=("$a") ;;
  esac
done
[ ${#dois[@]} -gt 0 ] || { echo "usage: $0 [--no-clone] <DOI> [<DOI> ...]" >&2; exit 2; }
mkdir -p "$ROOT"

papers="$(mktemp)"
trap 'rm -f "$papers"' EXIT

for doi in "${dois[@]}"; do
  echo "== fetch $doi" >&2
  json="$(fetchpdf "$doi" -o "$ROOT" --make-subfolder --get-xml-and-pdf \
            --pull-supplementary --pull-figures --on-existing supplement --json || true)"
  # Folder = first component of the fetched file's path under ROOT; else the
  # fetcher's own encoding of the DOI ('/' -> '--', ':' -> '~').
  name="$(printf '%s\n' "$json" | ROOT="$ROOT" "$PY" -I -c '
import json, os, sys
root = os.path.abspath(os.environ["ROOT"])
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("{"):
        continue
    rec = json.loads(line)
    p = rec.get("path")
    if p and os.path.abspath(p).startswith(root + os.sep):
        print(os.path.relpath(os.path.abspath(p), root).split(os.sep)[0]); break
')"
  if [ -z "$name" ]; then
    name="$(printf '%s' "$doi" | sed -e 's#/#--#g' -e 's#:#~#g')"
  fi
  if [ ! -d "$ROOT/$name" ]; then
    echo "!! nothing fetched for $doi (no $ROOT/$name); fetchpdf said:" >&2
    printf '%s\n' "$json" >&2
    continue
  fi
  echo "   -> $ROOT/$name" >&2
  echo "$name" >> "$papers"
done

[ -s "$papers" ] || { echo "nothing to analyse" >&2; exit 1; }

# No harvest budget (0 = unlimited): the default 200 truncated a 111-image SI
# (fphar.2022.870699) and left the rest uncompared.
# One paper, so the per-paper limit can be generous: the hybrid clone search on
# 274 panels (a raw-image SI) ran ~17 s/panel and hit the sweep's 600 s default.
args=(sweep "$ROOT" --papers "$papers" --include-supplements
      --keypoint-mode rootsift_g2nn --hires-pixels
      --max-panels "${DEEP_DIVE_MAX_PANELS:-0}"
      --timeout-s "${DEEP_DIVE_TIMEOUT:-10800}")
if [ "$clone" = 1 ]; then
  args+=(--copy-move --clone-engine "${DEEP_DIVE_CLONE_ENGINE:-hybrid_fast}")
  export METASCIENCE_IMAGE_EXPERIMENTS="${METASCIENCE_IMAGE_EXPERIMENTS:-clone_gate_v3}"
fi
echo "== sweep: $PY -m metascience_observatory_image_analysis ${args[*]}" >&2
"$PY" -m metascience_observatory_image_analysis "${args[@]}"

# Local review webapp: register the root as project $DEEPER_DIVES_PROJECT
# (default: the root's folder name, i.e. "deeper_dives") and ingest the runs
# just sealed. The running `--images-local` worker would also pick them up from
# the publication journal; this pass makes it happen without the webapp.
PROJECT="${DEEPER_DIVES_PROJECT:-$(basename "$ROOT")}"
echo "== import into local review project '$PROJECT'" >&2
"$PY" -m forensic_metascience_ai_toolkit.workbench.image_import \
  --root "$ROOT" --project "$PROJECT" \
  || echo "!! import failed; the running workbench worker may still ingest it" >&2

echo "== results" >&2
while read -r name; do
  d="$ROOT/$name"
  echo "$d"
  for f in image_duplication_findings.json panels/review/review_manifest.json \
           panels/image_track_status.json; do
    [ -e "$d/$f" ] && echo "   $f"
  done
done < "$papers"
