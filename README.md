# Metascience Observatory Image Analysis

Scientific image duplication detection, AI screening, retained evidence, and
optional local-database synchronization. Install the Forensic Metascience AI Toolkit first.
It supplies document extraction, model backends and the evidence archive.
The toolkit webapp is optional for local detection.

[Run a first audit](docs/first_audit.md) with two synthetic PDFs, check a
known match and open a local HTML report. The same guide covers batches,
supplements and portable webapp review. For cross-paper research, see
[experimental collection search](docs/experimental_reuse.md).

## License

Academic research and other noncommercial use are free, with no paper
limit or registration requirement. Commercial use requires a separate
paid license, including when a university researcher conducts a paid
audit for a commercial publisher. Contact the Metascience Observatory about
commercial licensing.
See [LICENSE](LICENSE) for attribution and redistribution requirements.
Third-party publications, model weights and dependencies have their own terms.

## Install from sibling checkouts

Use Python 3.11 or newer in a fresh virtual environment. From the root of
this checkout, clone the [public toolkit](https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit)
alongside it if you do not already have a copy.

```sh
git clone https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit.git ../forensic-metascience-ai-toolkit
python -m pip install -e ../forensic-metascience-ai-toolkit
python -m pip install -e '.[dev]'
metascience-observatory-image-analysis preflight
metascience-observatory-image-analysis detect paper.pdf
metascience-observatory-image-analysis analyze /path/to/paper
metascience-observatory-image-analysis sweep /path/to/corpus
metascience-observatory-image-analysis screen /path/to/corpus
metascience-observatory-image-analysis sync /path/to/corpus
```

The Python entry point is `metascience_observatory_image_analysis.pipeline.run`;
`python -m metascience_observatory_image_analysis` exposes the same CLI.
Use `--help` for the preserved image commands and options.

`detect` and `sweep` produce quarantined candidates. `analyze` performs mandatory
AI screening. Screening defaults to Luna through the Codex CLI, escalating to
Grok; existing `METASCIENCE_IMAGE_SCREEN` and `METASCIENCE_IMAGE_CONFIRM` settings
and CLI overrides remain supported. Install and authenticate the selected model
CLIs separately. Model calls may spend subscription quota or configured credits;
no credentials are bundled. Detection does not require those CLIs, a statistical
registry or statcheck; it does require the toolkit, which supplies the shared
runtime, extraction and archive modules.

The PMC figure fetcher sends no contact address by default. Set `NCBI_EMAIL`
locally to include a contact address in NCBI identifier conversion requests.
The address will appear in the request URL.

Single-paper deep dive: `scripts/deep_dive.sh <DOI> [...]` fetches the PDF,
JATS XML, supplementary files and publisher figures with `fetchpdf
--make-subfolder` into `$DEEPER_DIVES/<safe_doi>/` (default
`~/forensic_metascience_papers/deeper_dives`), then runs `sweep` on just those
folders with supplements, hi-res renditions and the intra-panel clone search
(`--clone-engine hybrid_fast` behind `clone_gate_v3`; `DEEP_DIVE_CLONE_ENGINE`
picks `hybrid` or `hybrid_core` instead); `--no-clone` skips the clone search.
It never spends. `--copy-move` on `sweep` and `detect` now defaults to
`--clone-engine hybrid_fast` and turns on `clone_gate_v3` with it; pass
`--clone-engine hybrid`, `hybrid_core` or `legacy` to choose another engine.

Docling retains the established source-reader pin. OpenCV is pinned to 4.12.0.88:
a clean-install test on September 11, 2026 found that OpenCV 5 changed the
footer-mask positive control. Both OpenCV wheel names are constrained because
Docling/RapidOCR also depends on the non-headless distribution. OCR is optional (`.[ocr]`
plus the Tesseract executable); video encoding uses ffmpeg when installed.
Missing capabilities are reported explicitly, never interpreted as clean papers.

Database support requires `.[db]`. Set `METASCIENCE_DB_URL` (a database on this machine; remote hosts are refused) to
the existing database; alternatively set `METASCIENCE_ENV_FILE` to an explicit
trusted configuration file. Corpus-local `.env` files are never auto-loaded.
The existing database schema must already be provisioned by the workbench.
Local runs require no database. Existing screen/sweep commands preserve their
configured auto-sync behavior; `METASCIENCE_NO_DB_PUSH=1` disables it. `sync`
retries retained image records and reports pending errors. Only compact records
and artifact references are synchronized; source files and media remain local.

Artifacts retain the established `panels/`, `forensic_review_image/`,
`.image_track/`, and `.analysis_runs/` contracts. Human rejections, publication
revocations, historical runs, and retirement tombstones remain authoritative.

## Development

Run these checks in the installed environment.

```sh
python -m pytest -q -x
python -m ruff check src
python -m build
```

This snapshot includes synthetic checks and the paper-and-supplement demo.
Research collections, evaluation records, private reviews, model weights and
development history are excluded. Commands for benchmark scoring require
separate data and configuration. Internal collection names were removed
from source comments and documentation, which changes source fingerprints.
Do not reuse earlier validation stamps for this build.

### Single-paper CPU parallelism

`sweep --image-workers 0` (the default) shares available CPUs among the selected
papers; a single paper can use the full CPU budget for pair comparisons and
per-panel clone searches. `--image-workers 1` selects serial processing. Memory
headroom can reduce concurrent clone workers. Live tqdm progress, atomic
`panels/analysis_progress.json`, and retained stage timings expose completed
work and unresolved work.

### Interpreting a match

A matching image can be legitimate. Compare the source panels, captions,
conditions and supplementary files before drawing a conclusion. A skipped
check or unavailable image is a gap in coverage. The
[synthetic example](docs/first_audit.md) tests one known match across two
PDFs. It does not measure accuracy on the literature.
