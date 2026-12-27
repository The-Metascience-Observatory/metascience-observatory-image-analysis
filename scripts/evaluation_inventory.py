"""Read-only storage inventory. Output may contain private paths. Never commit it."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def _outcomes(folder, meta):
    """A benchmark schedules each selected case once per configured variant."""
    cases = Counter()
    predictions = {}
    with (folder / "results.jsonl").open() as results:
        for line in results:
            case = json.loads(line)
            key = (case["case_id"], case.get("variant"))
            if key in predictions:
                raise ValueError(f"Repeated case and variant {key}")
            cases[case["status"]] += 1
            predictions[key] = (case["status"], case["predicted"])
    if not predictions:
        raise ValueError("Empty results")
    if "selection" in meta:
        expected = {
            (case_id, variant)
            for case_id in meta["selection"]["selected_case_ids"]
            for variant in meta["variants"]
        }
        if predictions.keys() != expected:
            raise ValueError("Results do not match the selected cases and variants")
    return cases, predictions


def inventory(datasets: Path, gate: Path):
    """Count each allocated inode once across runs. References are a lower bound."""
    if not datasets.is_dir() or not (gate / "baseline.json").is_file():
        raise ValueError("Both the datasets directory and gate baseline are required")
    records = {
        p.relative_to(gate).as_posix(): p.read_text() for p in gate.rglob("*.json") if p.is_file()
    }
    outcomes = {}
    seen = set()
    rows = []
    errors = []

    def failed(exc):
        errors.append(str(exc))

    for folder in sorted(datasets.iterdir()):
        if folder.is_symlink() or not folder.is_dir():
            errors.append(f"Skipped unexpected entry: {folder}")
            continue
        sizes = Counter()
        counts = Counter()
        refs = sorted(name for name, body in records.items() if folder.name in body)
        row = dict(
            run=folder.name,
            references=refs,
            allocated_bytes=sizes,
            files=counts,
            disposition="protect" if refs else "review",
        )
        rows.append(row)
        before = len(errors)
        try:
            if any((folder / f).is_symlink() for f in ("run.json", "results.jsonl")):
                raise ValueError("Run metadata is linked")
            meta = json.loads((folder / "run.json").read_text())
            row["dataset"] = meta["dataset"]
            row["case_status"], outcomes[folder.name] = _outcomes(folder, meta)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{folder}: {exc}")
        for root, dirs, files in os.walk(folder, onerror=failed):
            directory_names = set(dirs)
            for name in dirs + files:
                path = Path(root) / name
                if path.is_symlink():
                    errors.append(f"Skipped symlink: {path}")
                    continue
                if name in directory_names:
                    continue
                try:
                    st = path.stat(follow_symlinks=False)
                except OSError as exc:
                    failed(exc)
                    continue
                group = (
                    "case_pdf"
                    if name == "input.pdf"
                    else "panel_png"
                    if path.suffix == ".png" and "panels" in path.parts
                    else "other"
                )
                counts[group] += 1
                key = st.st_dev, st.st_ino
                if key not in seen:
                    sizes[group] += st.st_blocks * 512
                    if st.st_nlink > 1:
                        seen.add(key)
        if len(errors) > before:
            row["disposition"] = "protect"
            row["incomplete_inventory"] = True
    for row in rows:
        if row["disposition"] != "review":
            continue
        # Identical labels do not imply identical evidence or equivalent settings.
        row["same_case_status_and_prediction"] = [
            other["run"]
            for other in rows
            if other["references"]
            and not other.get("incomplete_inventory")
            and other["dataset"] == row["dataset"]
            and outcomes[other["run"]] == outcomes[row["run"]]
        ]
    if not rows:
        errors.append("No dataset runs found")
    return {
        "root": str(datasets),
        "runs": rows,
        "errors": errors,
        "warning": "No deletion authorized. File sizes do not establish recoverable space.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("--gate", type=Path, default=Path("eval/gate"))
    args = parser.parse_args()
    result = inventory(args.datasets, args.gate)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["errors"])))
