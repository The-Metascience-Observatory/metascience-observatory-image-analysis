"""The same explicit execution controls on host and standalone commands."""

from pathlib import Path
import json

import typer


def register(app):
    @app.command("compute-status")
    def status():
        """Show detected versus selected execution, without loading analysis models."""
        from .devices import requested, discover, resolve

        report = {"requested": requested(), "workloads": {}}
        if requested() != "cpu":
            report["hardware"] = discover()
        for name in ("craft", "panel", "document", "match", "overlap", "blot_ncc"):
            try:
                report["workloads"][name] = resolve(name).record()
            except Exception as exc:
                report["workloads"][name] = {"status": "unavailable", "reason": str(exc)}
        report["workloads"]["video"] = {
            "requested": requested("video"),
            "selection": "auto uses a validated clip-geometry profile, otherwise software H.264",
        }
        report["cpu_workloads"] = [
            "exact identity",
            "decoding",
            "SIFT",
            "descriptor matching (when `match` resolves to cpu)",
            "geometric verification",
            "statistical measurements",
        ]
        typer.echo(json.dumps(report, indent=2))

    @app.command("compute-calibrate")
    def calibrate(
        images: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
    ):
        """Compare real CPU/GPU masks and save a machine-local qualified profile."""
        from .profiles import calibrate_craft

        result = calibrate_craft(images, device, output, save=save)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "trials"}, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-match")
    def calibrate_match(
        images: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
    ):
        """Prove the exact descriptor-gate kernel equals cv2.BFMatcher on real
        SIFT descriptors (every image against every other), and on success
        save the machine-local qualification `auto` needs."""
        from .profiles import calibrate_match_workload

        result = calibrate_match_workload(images, device, output, save=save)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "mismatches"}, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-panel")
    def calibrate_panel(
        images: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
    ):
        """Panel detector CPU vs device under the DECISION-EQUIVALENCE contract
        (identical boxes, classes, kept panels; confidences within 1e-4, none
        near a threshold); on success save the qualification."""
        from .profiles import calibrate_panel_workload

        result = calibrate_panel_workload(images, device, output, save=save)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "not_equivalent"}, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-overlap")
    def calibrate_overlap(
        images: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
        max_pairs: int = typer.Option(200, "--max-pairs"),
    ):
        """Tier 6's masked NCC map, numpy vs `device` (float64 FFT), on real
        panel pairs: the same translation and the same values to 1e-9, or the
        device is not qualified."""
        from .profiles import calibrate_overlap_workload

        result = calibrate_overlap_workload(images, device, output, save=save, max_pairs=max_pairs)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "not_equivalent"}, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-blot")
    def calibrate_blot(
        papers: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
        max_pairs: int = typer.Option(4000, "--max-pairs", help="Strip pairs per paper"),
    ):
        """The blot pass's strip alignment search, numpy vs `device` (batched
        float64 FFT), on real strip pairs of swept papers (a JSON list of paper
        directories): the same alignment and shape_r to 1e-9 on every
        candidate (exact ties excepted), AND faster than the CPU on them, or
        the device is not qualified."""
        from .profiles import calibrate_blot_workload

        result = calibrate_blot_workload(papers, device, output, save=save, max_pairs=max_pairs)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "not_equivalent"}, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-document")
    def calibrate_document(
        pdfs: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
        max_pdfs: int = typer.Option(30, "--max-pdfs"),
    ):
        """Docling (layout, tables, OCR) CPU vs `device` on scratch copies of
        real PDFs; qualifies only when text, pages, references and every table
        cell are identical. `pdfs` is a JSON list of PDF paths."""
        from .profiles import calibrate_document_workload

        result = calibrate_document_workload(pdfs, device, output, save=save, max_pdfs=max_pdfs)
        typer.echo(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        for row in result["rows"]:
            if row["problems"]:
                typer.echo(f"{row['path']}: {row['problems'][:3]}")
        if not result["passed"]:
            raise typer.Exit(1)

    @app.command("compute-calibrate-video")
    def calibrate_video(
        source: Path = typer.Argument(..., exists=True),
        output: Path = typer.Option(..., "--output"),
        device: str = typer.Option("cuda:0", "--device"),
        save: bool = typer.Option(False, "--save-profile"),
    ):
        """Compare validated CPU/GPU video encoding for this exact clip geometry."""
        from .video_calibration import compare

        result = compare(source, output, device=device, save=save)
        typer.echo(json.dumps(result, indent=2))
        if not result["passed"]:
            raise typer.Exit(1)
