"""Write source snapshots atomically, each with a manifest of file sizes and SHA-256 checksums."""

import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANIFEST_NAME = "manifest.json"

logger = logging.getLogger(__name__)


def _file_entry(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": sha256}


def write_snapshot(target: Path, fill: Callable[[Path], dict[str, Any]], force: bool) -> Path:
    """Run `fill` into a staging folder, add a manifest, then rename the folder to `target`.

    `fill` writes the snapshot's files into the folder it is given and returns a description
    of where they came from. The rename is the commit point: a crash or error leaves only a
    `.partial` folder, never a `target` that looks complete.
    """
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
