# Audit a paper and its supplements

Use Python 3.11 or newer and install both packages as described in the
[README](../README.md). The commands below use the image repository as the
working directory. Use a new, private output location. No AI provider,
database or webapp is needed for detection and HTML reports.

## Check the installation with a known match

The example creates two PDFs with the same synthetic image. It refuses to
replace an existing sample paper.

```sh
python examples/supplement_demo.py demo-project
metascience-observatory-image-analysis sweep demo-project --include-supplements --no-fetch-pmc-figures --panel-detector gutter --jobs 1 --image-workers 1
metascience-observatory-image-analysis review-export demo-project demo-report
```

Open `demo-report/index.html`. Look for the image from Figure 1 of
`sample-paper.pdf` next to Figure S1 from `supplement.pdf`. The expected
candidate is `identical_stream`. Missing evidence, a skipped check or a
failed run needs investigation. No candidate count can establish that a
paper is free of duplication. The example tests exact image reuse, not
performance on real articles.

## Use your own files

Use one directory per paper under a project directory. Name the main PDF
after its directory so the software can identify it. Keep supplementary
PDFs alongside it. Save results outside the project directory.

```text
project/
  paper-a/
    paper-a.pdf
    supporting-information.pdf
  paper-b/
    paper-b.pdf
```

For a single paper use a project with one directory. For a batch, use
the same commands with more paper directories. Start with a small sample.

```sh
metascience-observatory-image-analysis sweep project --include-supplements --no-fetch-pmc-figures --jobs 2 --image-workers 1 --limit 5
metascience-observatory-image-analysis review-export project first-report
```

Remove `--limit 5` to continue. Repeat the sweep with the same settings to
resume. The sweep checks stored completion stamps. A changed detector,
changed inputs or changed analysis settings may trigger new work. The
`--jobs` option limits concurrent papers and `--image-workers` controls
workers within a paper. Inspect `panels/image_track_status.json` for each
paper's attempted checks and `image_duplication_findings.json` for its
candidates. Inspect the recorded documents and skipped files to verify
supplement coverage. See [panel detector setup](panel_detector_weights.md)
for optional operator-supplied weights. Gutter splitting cannot classify charts.

Add `--copy-move` to search for duplicated regions inside a panel.
This costs extra processing time. The December 9 targeted evaluation did
not exercise that option. Detection candidates stay quarantined. AI
screening is a separate step that can send evidence to a provider and
consume credits. Check `metascience-observatory-image-analysis screen --help`
and the provider settings before using it. A saved model response is not
a human decision or permission to publish.

## Review locally or on another computer

Use a new destination for every export. The HTML command reads the latest
attempts in the project's sealed run archive. Keep the HTML and its media
folder together. The lightweight `detect` command by itself does not create
the project archive required here.

For local webapp review, use **Add folder** in the toolkit's project
settings with the project root. To ingest a registered project explicitly,
run this where the toolkit workbench is initialized.

```sh
python -m forensic_metascience_ai_toolkit.workbench.image_import --root project
```

For a second machine, finish pending work, then make a portable copy.

```sh
metascience-observatory-image-analysis review-export project review-copy --portable
```

Transfer the entire directory, including the hidden `.analysis_runs` folder.
Import `review-copy` with the same command on the destination machine.
Use a distinct project name if another folder already uses that name.
The export copies sealed image runs and their referenced objects, retirement
markers and archived review events. It omits live database-only decisions,
unsealed workspaces and publication grants. It does not synchronize future
changes. The importer skips previously imported runs with the same digest.

**Treat both exports as private.** The portable copy can contain original
PDFs, supplementary material, paths, earlier attempts and reviewer identities.
Check the contents and sharing rights before transferring it. Neither export
is intended for a public repository.
