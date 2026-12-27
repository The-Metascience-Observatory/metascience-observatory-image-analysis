"""Local dataset and evaluation storage. No folders are created at import."""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    configured = os.getenv("METASCIENCE_IMAGE_DATA_ROOT")
    if configured:
        return Path(configured).expanduser()
    # Preserve the established external store on workstations that have it.
    legacy = (Path("/media") / Path.home().name / "data"
              / "agent_for_forensic_metascience_image_analysis_files")
    if (legacy / "ground_truth").is_dir():
        return legacy
    data = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data / "metascience-observatory" / "image-analysis"


DATA_ROOT = data_root()
DATASETS_DEFAULT = DATA_ROOT / "ground_truth" / "public_datasets"
RUNS_DEFAULT = DATA_ROOT / "performance" / "runs"


def datasets_root() -> Path:
    """`$METASCIENCE_IMAGE_DATASETS`, else the public-dataset store on the data disk."""
    env = os.environ.get("METASCIENCE_IMAGE_DATASETS")
    return Path(env).expanduser() if env else DATASETS_DEFAULT


def runs_root() -> Path | None:
    """`$METASCIENCE_IMAGE_RUNS`, else the runs store on the data disk if it exists."""
    env = os.environ.get("METASCIENCE_IMAGE_RUNS")
    if env:
        return Path(env).expanduser()
    return RUNS_DEFAULT if RUNS_DEFAULT.is_dir() else None
