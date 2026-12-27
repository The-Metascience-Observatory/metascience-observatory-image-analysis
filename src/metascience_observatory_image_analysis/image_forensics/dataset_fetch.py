"""Reproducible, local-only storage for third-party image benchmark downloads.

Download receipts describe bytes actually obtained, not intended downloads.
Archives and extracted data stay outside Git; provenance documentation is tracked.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tarfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from ..atomicio import atomic_write_text

WIFS_REV = "22e3ec9e6ad729323f6f82b33873128353ae6e12"
BIOFORS_REV = "19a2b9b10471d4ca053a457978cfe03ea9c8c8eb"
RSIIL_REV = "e918fc72e19efac55d911dfb61e3beba3bdc55e8"
SOURCES = {
    "wifs2024": [
        {"name": "wifs2024.zip", "url": f"https://codeload.github.com/polimi-ispl/western-blot-synthetic-manipulation-localization/zip/{WIFS_REV}",
         "revision": WIFS_REV, "unpack": "wifs2024", "strip_root": True, "budget_bytes": 800_000_000},
    ],
    "biofors": [
        {"name": "biofors-code.zip", "url": f"https://codeload.github.com/vimal-isi-edu/BioFors/zip/{BIOFORS_REV}",
         "revision": BIOFORS_REV, "unpack": "biofors", "strip_root": True, "budget_bytes": 100_000_000},
        {"name": "biofors.tar", "url": "https://drive.google.com/uc?id=1UVSJ6h7r8pmOWYZkqWeAZ_YvwbFr1wV3",
         "unpack": "biofors", "gdrive": True, "budget_bytes": 4_500_000_000},
    ],
    # The ELIS panel-extractor's own figure/panel-box set (Cardenuto, Moreira,
    # Rocha 2024): 3,232 train + 601 test figures with YOLO-format panel boxes
    # in five classes. CC-licensed PMC figures, author's annotation. Used by
    # `panel_box_benchmark` as the only panel BOUNDING-BOX ground truth we
    # have; the test split is also the learned detector's own test split, so
    # learned-detector numbers on it are a sanity check, not an evaluation.
    "panels600": [
        {"name": "panels-extraction-dataset.zip",
         "url": "https://drive.google.com/uc?id=1yPYO3_aM0vL4oFcQqkoXwgRMQmXGexJU",
         "sha256": "a42495e79181cc3b1819689008e5bb6363b2bf7ee624eff3d9b0f22679ff520f",
         "unpack": "panels600", "strip_root": True, "gdrive": True,
         "budget_bytes": 450_000_000},
    ],
    "rsiid": [
        {"name": "rsiid-sources.zip", "url": "https://zenodo.org/records/15095089/files/artificial_forgery_src_data.zip?download=1",
         "md5": "73580eaec4b17dd738fe6bed4f66dd67", "unpack": "rsiid/sources", "budget_bytes": 1_500_000_000},
        {"name": "template.zip", "url": "https://zenodo.org/records/15095089/files/template.zip?download=1",
         "md5": "586a84709b349122b3753e0142951a57", "unpack": "rsiid/templates", "budget_bytes": 500_000_000},
        # The 7z archives extract with a local 7z tool when one is installed
        # (`extract_7z`); the archive roots are `testset/` and `trainset/`, so
        # the destination is the dataset folder itself. Verified 2026-09-11:
        # testset.7z = 19,836,278,133 bytes, 110,300 files, 22.3 GB extracted.
        {"name": "testset.7z", "url": "https://zenodo.org/records/15095089/files/testset.7z?download=1",
         "md5": "c3a4a68b7db4c3d550f3cacbe796e702", "budget_bytes": 22_000_000_000,
         "unpack_7z": "rsiid", "unpack_marker": "rsiid/testset"},
        {"name": "trainset.7z", "url": "https://zenodo.org/records/15095089/files/trainset.7z?download=1",
         "md5": "7f3dd5edd3aa52dc0d30889c428938f1", "budget_bytes": 40_000_000_000,
         "unpack_7z": "rsiid", "unpack_marker": "rsiid/trainset"},
    ],
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def safe_extract(archive: Path, destination: Path, strip_root: bool = False) -> None:
    """Never execute downloaded code or extract links/traversal paths."""
    destination.mkdir(parents=True, exist_ok=True)
    def target(name):
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name:
            raise ValueError(f"unsafe archive member: {name}")
        parts = p.parts[1:] if strip_root else p.parts
        if not parts:
            return None
        out = destination.joinpath(*parts)
        if not out.resolve().is_relative_to(destination.resolve()):
            raise ValueError(f"archive member escapes destination: {name}")
        return out
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            required = sum(m.file_size for m in z.infolist())
            if shutil.disk_usage(destination).free < required + 1_000_000_000:
                raise OSError("insufficient free space to extract archive with 1 GB reserve")
            for m in z.infolist():
                out = target(m.filename)
                if stat.S_ISLNK(m.external_attr >> 16):
                    raise ValueError(f"archive symlink refused: {m.filename}")
                if out is None or m.is_dir():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members = t.getmembers()
            if shutil.disk_usage(destination).free < sum(m.size for m in members) + 1_000_000_000:
                raise OSError("insufficient free space to extract archive with 1 GB reserve")
            for m in members:
                out = target(m.name)
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f"non-regular archive member refused: {m.name}")
                if out is None or m.isdir():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        raise ValueError(f"unsupported or corrupt archive: {archive}")


def _seven_zip_tool() -> str | None:
    for name in ("7z", "7za", "7zr"):
        tool = shutil.which(name)
        if tool:
            return tool
    return None


def extract_7z(archive: Path, destination: Path, tool: str | None = None) -> dict:
    """Extract a 7z archive with the system tool, refusing unsafe members.

    Lists first (`-slt`), refuses absolute paths, `..` segments and symlink
    members, checks free space against the listed sizes with the same 1 GB
    reserve `safe_extract` keeps, then extracts. Returns a small receipt.
    A missing tool is an OSError that NAMES the tool to install.
    """
    import subprocess
    tool = tool or _seven_zip_tool()
    if not tool:
        raise OSError("no 7z tool installed (7z/7za/7zr); install p7zip-full to extract .7z archives")
    listing = subprocess.run([tool, "l", "-slt", "-ba", str(archive)], capture_output=True, text=True, check=True).stdout
    total, n_files = 0, 0
    for block in listing.split("\n\n"):
        fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        name = fields.get("Path")
        if not name:
            continue
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name:
            raise ValueError(f"unsafe archive member: {name}")
        attrs = fields.get("Attributes", "")
        if "l" in attrs.split()[0] if attrs else False:
            raise ValueError(f"archive symlink refused: {name}")
        if fields.get("Folder", "-") == "-":
            n_files += 1
            total += int(fields.get("Size") or 0)
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < total + 1_000_000_000:
        raise OSError("insufficient free space to extract archive with 1 GB reserve")
    subprocess.run([tool, "x", "-y", "-bd", f"-o{destination}", str(archive)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return {"tool": tool, "n_files": n_files, "bytes": total, "extracted_to": str(destination)}


def fetch_datasets(root: Path, dataset: str = "all", *, rsiid_train: bool = False,
                   rsiid_test: bool = True) -> dict:
    """Fetch all requested sources, retaining individual failure receipts.

    RSIID 7z files are checksum-verified downloads only. Extraction requires
    additional space and an installed 7z tool; see docs/datasets/rsiid.md.
    """
    root = root.resolve()
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    receipt_path = root / "downloads.json"
    previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {"files": {}}
    receipt = {"schema_version": 1, "updated_at": datetime.now(timezone.utc).isoformat(),
               "files": previous.get("files", {})}
    names = list(SOURCES) if dataset == "all" else [dataset]
    if any(n not in SOURCES for n in names):
        raise ValueError(f"unknown dataset: {dataset}")
    for name in names:
        for spec in SOURCES[name]:
            if spec["name"] == "trainset.7z" and not rsiid_train:
                continue
            if spec["name"] == "testset.7z" and not rsiid_test:
                continue
            key = f"{name}/{spec['name']}"
            path = downloads / spec["name"]
            row = {"dataset": name, "url": spec["url"], "path": str(path),
                   "revision": spec.get("revision"), "attempted_at": datetime.now(timezone.utc).isoformat()}
            try:
                if not path.exists():
                    if shutil.disk_usage(root).free < spec["budget_bytes"] + 3_000_000_000:
                        raise OSError(f"insufficient storage: need {spec['budget_bytes']} bytes plus 3 GB reserve")
                    part = path.with_suffix(path.suffix + ".part")
                    if spec.get("gdrive"):
                        import gdown
                        if not gdown.download(spec["url"], str(part), quiet=True, resume=True):
                            raise OSError("Google Drive download failed")
                    else:
                        # A large interrupted archive can resume, but only if the
                        # server acknowledges the exact requested byte range.
                        for attempt in range(3):
                            try:
                                offset = part.stat().st_size if part.exists() else 0
                                headers = {"User-Agent": "metascience-image-benchmark"}
                                if offset:
                                    headers["Range"] = f"bytes={offset}-"
                                request = urllib.request.Request(spec["url"], headers=headers)
                                with urllib.request.urlopen(request, timeout=45) as response:
                                    append = offset > 0 and response.status == 206
                                    if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                                        raise ValueError("server returned an unexpected download range")
                                    expected = response.headers.get("Content-Length")
                                    with part.open("ab" if append else "wb") as out:
                                        start = out.tell()
                                        shutil.copyfileobj(response, out, 1024 * 1024)
                                        received = out.tell() - start
                                    if expected is not None and received != int(expected):
                                        raise OSError("incomplete HTTP download")
                                break
                            except OSError:
                                if attempt == 2:
                                    raise
                                time.sleep(1)
                    part.replace(path)
                actual = sha256(path)
                old = previous.get("files", {}).get(key, {})
                if old.get("sha256") and old["sha256"] != actual:
                    raise ValueError("archive changed since previous verified receipt")
                if spec.get("sha256") and spec["sha256"] != actual:
                    raise ValueError("archive does not match the pinned sha256")
                if spec.get("md5"):
                    with path.open("rb") as stream:
                        md5 = hashlib.file_digest(stream, "md5").hexdigest()
                    if md5 != spec["md5"]:
                        raise ValueError("archive does not match publisher MD5")
                    row["publisher_md5_verified"] = md5
                row.update(bytes=path.stat().st_size, sha256=actual, status="downloaded")
                if spec.get("unpack"):
                    destination = root / spec["unpack"]
                    safe_extract(path, destination, spec.get("strip_root", False))
                    row.update(status="extracted", extracted_to=str(destination))
                elif path.suffix == ".7z" and spec.get("unpack_7z"):
                    destination = root / spec["unpack_7z"]
                    marker = root / spec.get("unpack_marker", spec["unpack_7z"])
                    if marker.is_dir() and any(marker.iterdir()):
                        row.update(status="extracted", extracted_to=str(destination),
                                   detail="already extracted; not re-extracted")
                    elif _seven_zip_tool():
                        receipt_7z = extract_7z(path, destination)
                        row.update(status="extracted", extracted_to=str(destination),
                                   n_files=receipt_7z["n_files"])
                    else:
                        row["detail"] = ("Verified archive; no 7z tool installed, extraction not performed "
                                         "(install p7zip-full and re-run).")
                elif path.suffix == ".7z":
                    row["detail"] = "Verified archive; extraction not performed."
            except Exception as exc:  # named receipt, including optional gdown errors
                row.update(status="unavailable", detail=f"{type(exc).__name__}: {exc}")
            receipt["files"][key] = row
            write_json(receipt_path, receipt)
            print(f"{key}: {row['status']} {row.get('detail', '')}", flush=True)
    return receipt
