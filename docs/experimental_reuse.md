# Experimental cross-paper image search

Use `metascience-observatory-image-analysis corpus --help` for a collection
of local paper folders. For the separate large-scale pilot below, use a
local PMC open-access mirror in the layout expected by `pmc-oa-mirror`.
This pilot does not provide an index of Europe PMC. It uses prepared
shards, an operator-supplied panel model and descriptor models, and a GPU.
It is independent of the ordinary PDF sweep.

## Configure one collection

Use a fresh directory for each mirror and preparation configuration.
Set the same variables in every shell running a stage.

```sh
export METASCIENCE_REUSE_ROOT="$HOME/pmc-reuse/pilot"
export METASCIENCE_REUSE_MIRROR="$HOME/pmc-oa"
python -m metascience_observatory_image_analysis.image_forensics.corpus_prep --help
```

The default mirror is `mirror/` under the root. The default preparation
output is `prep/` by convention. Pass it explicitly to the preparation
command. On Linux, the wrapper below uses a systemd user scope with a
memory limit. Set `METASCIENCE_TRT_ENV` to the TensorRT environment and
configure your model paths before running it.

```sh
scripts/corpus_prep_run.sh "$METASCIENCE_REUSE_MIRROR" "$METASCIENCE_REUSE_ROOT/prep" --articles 100
python scripts/reuse_scan_collect.py
```

For existing prepared data, set `METASCIENCE_REUSE_SHARDS` to one or more
shard directories separated by the platform path separator (colon on Linux).
Preserve their order. The collector records the paths and chunk list in
`reuse_scan_v1/`. Use a fresh root if that list changes. Previous research
runs with custom locations stay in place.

## Run and inspect the pilot

Check the collection summary for available panels, missing classifications
and descriptor coverage. The GPU steps require a file named `SCAN_GO` in
the root. Create it only once the GPU and memory budget are available.
The following steps read local data. The fetch step reads selected pixels
from the mirror.

```sh
python scripts/reuse_scan_fingerprints.py
python scripts/reuse_scan_keypoints.py --panels 10000
python scripts/reuse_scan_confirm.py nominate --cap 1000
python scripts/reuse_scan_confirm.py fetch
python scripts/reuse_scan_confirm.py match --minutes 30
python scripts/reuse_scan_labels.py
python scripts/reuse_scan_report.py
metascience-observatory-image-analysis reuse-scan-export "$METASCIENCE_REUSE_ROOT/reuse_scan_v1" --dry-run
```

Inspect `report.json` and `report.md`. Check nominated, selected, attempted
and unavailable counts separately. A time limit can leave selected pairs
unchecked. A confirmed match is a candidate for review. The pilot does not
establish why two articles share an image. Remove `--dry-run` to create
a review project. The default is `review/` under the root. Override it with
`--review-root` or `METASCIENCE_REUSE_REVIEW`. Use the [review instructions](first_audit.md)
to inspect the sealed results. The separate AI triage scripts are research
tools with additional provider requirements and are outside this workflow.
