"""Write source snapshots atomically, each with a manifest of file sizes and SHA-256 checksums."""

import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yaml

from stockpred.utils.paths import CONFIG_DIR
from stockpred.utils.provenance import code_version

MANIFEST_NAME = "manifest.json"
DATED_SOURCES = ("cboe", "french")

logger = logging.getLogger(__name__)


def _file_entry(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": sha256}


def write_snapshot(target: Path, fill: Callable[[Path], dict[str, Any]], force: bool) -> Path:
    """Run `fill` (writes files, returns their origin) into a `.partial` folder, add a manifest,
    then rename it to `target`, so a crash never leaves a complete-looking `target`."""
    if (target / MANIFEST_NAME).exists() and not force:
        logger.info("Skipping %s: snapshot already exists (use --force to redo)", target)
        return target

    staging = target.with_name(target.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    origin = fill(staging)
    files = {
        p.relative_to(staging).as_posix(): _file_entry(p)
        for p in sorted(staging.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "origin": origin,
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
    }
    (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))

    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    logger.info("Wrote %s (%d files)", target, len(files))
    return target


def snapshot_label(source: str, data_dir: Path) -> str:
    """The snapshot of `source` named in configs/data.yaml. Cboe and Ken French serve only their
    latest files, so a machine without that download date uses its newest complete download."""
    label: str = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text())[source]
    if source not in DATED_SOURCES:
        return label
    downloads = sorted(
        m.parent.name for m in (data_dir / "raw" / source).glob(f"*/{MANIFEST_NAME}")
    )
    if label in downloads or not downloads:
        return label
    logger.warning(
        "No %s snapshot %s here, using the newest download %s", source, label, downloads[-1]
    )
    return downloads[-1]


class Interim(NamedTuple):
    tables: dict[str, pd.DataFrame]
    origin: dict[str, Any]
    audit: dict[str, Any]  # rows dropped, quarantined or changed, and why


def raw_origin(data_dir: Path, *snapshots: Path) -> dict[str, Any]:
    """Map each input snapshot to its manifest's checksum, which pins every file in it."""
    return {
        "inputs": {
            s.relative_to(data_dir).as_posix(): _file_entry(s / MANIFEST_NAME)["sha256"]
            for s in snapshots
        }
    }


def before_vault(table: pd.DataFrame, vault: pd.Timestamp) -> pd.DataFrame:
    return table[table["date" if "date" in table else "session"] < vault]


def write_interim(target: Path, interim: Interim, audit_path: Path, vault: pd.Timestamp) -> Path:
    """Overwrite `target` with one `<name>.parquet` per table, and write the audit JSON with the
    data and code it came from. Each table also gets a `<name>.csv` for reading by eye, cut before
    the vault so it never shows vault rows; code reads only the Parquet."""

    def fill(folder: Path) -> dict[str, Any]:
        for name, table in interim.tables.items():
            table.to_parquet(folder / f"{name}.parquet", index=False)
            before_vault(table, vault).to_csv(folder / f"{name}.csv", index=False)
        return interim.origin

    write_snapshot(target, fill, force=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit = {"origin": interim.origin, "code": code_version(), **interim.audit}
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    return target
