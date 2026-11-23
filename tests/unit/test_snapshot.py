import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from stockpred.data.snapshot import (
    MANIFEST_NAME,
    Interim,
    snapshot_label,
    write_interim,
    write_snapshot,
)
from stockpred.utils.paths import CONFIG_DIR
from stockpred.utils.provenance import code_version

VAULT = pd.Timestamp("2016-01-04")


def _write_two_files(folder: Path) -> dict[str, Any]:
    (folder / "a.csv").write_bytes(b"x,y\n1,2\n")
    (folder / "sub").mkdir()
    (folder / "sub" / "b.txt").write_bytes(b"hello")
    return {"source": "test"}


def test_snapshot_has_manifest_with_checksums_and_no_partial_left(tmp_path: Path) -> None:
    target = write_snapshot(tmp_path / "snap", _write_two_files, force=False)

    manifest = json.loads((target / MANIFEST_NAME).read_text())
    assert manifest["origin"] == {"source": "test"}
    assert sorted(manifest["files"]) == ["a.csv", "sub/b.txt"]
    assert manifest["files"]["sub/b.txt"] == {
        "bytes": 5,
        "sha256": hashlib.sha256(b"hello").hexdigest(),
    }
    assert [p.name for p in tmp_path.iterdir()] == ["snap"]


def test_failed_fill_never_creates_the_target(tmp_path: Path) -> None:
    def fail(folder: Path) -> dict[str, Any]:
        (folder / "half.csv").write_bytes(b"x")
        raise ConnectionError("download dropped")

    with pytest.raises(ConnectionError):
        write_snapshot(tmp_path / "snap", fail, force=False)

    assert not (tmp_path / "snap").exists()


def test_existing_snapshot_is_skipped_unless_forced(tmp_path: Path) -> None:
    calls = []

    def fill(folder: Path) -> dict[str, Any]:
        calls.append(folder)
        return _write_two_files(folder)

    for force in (False, False, True):
        write_snapshot(tmp_path / "snap", fill, force)

    assert len(calls) == 2


def test_interim_rerun_overwrites_with_identical_output(tmp_path: Path) -> None:
    table = pd.DataFrame({"date": pd.to_datetime(["2013-01-02"]), "value": [1.5]})
    interim = Interim({"t": table}, {"inputs": {}}, {"rows_dropped": 0})
    audit_path = tmp_path / "audits" / "t.json"

    hashes = []
    for _ in range(2):
        target = write_interim(tmp_path / "interim", interim, audit_path, VAULT)
        hashes.append(json.loads((target / MANIFEST_NAME).read_text())["files"])

    assert hashes[0] == hashes[1]
    assert sorted(p.name for p in target.iterdir()) == [MANIFEST_NAME, "t.csv", "t.parquet"]
    pd.testing.assert_frame_equal(pd.read_parquet(target / "t.parquet"), table)
    audit = json.loads(audit_path.read_text())
    assert audit == {"origin": {"inputs": {}}, "code": code_version(), "rows_dropped": 0}


@pytest.mark.parametrize("column", ["date", "session"])
def test_csv_copy_never_shows_vault_rows_but_the_parquet_keeps_them(
    tmp_path: Path, column: str
) -> None:
    table = pd.DataFrame({column: pd.to_datetime(["2015-12-31", "2016-01-04"]), "value": [1, 2]})
    target = write_interim(
        tmp_path / "interim", Interim({"t": table}, {}, {}), tmp_path / "t.json", VAULT
    )

    assert pd.read_csv(target / "t.csv")["value"].tolist() == [1]
    assert len(pd.read_parquet(target / "t.parquet")) == 2


def test_dated_source_falls_back_to_the_newest_complete_download(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pinned = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text())
    for name in ("2099-01-01", "2099-02-01"):
        write_snapshot(tmp_path / "raw" / "cboe" / name, _write_two_files, force=False)
    (tmp_path / "raw" / "cboe" / "2099-03-01.partial").mkdir()

    with caplog.at_level(logging.WARNING):
        assert snapshot_label("cboe", tmp_path) == "2099-02-01"
    assert "2099-02-01" in caplog.text

    write_snapshot(tmp_path / "raw" / "cboe" / pinned["cboe"], _write_two_files, force=False)
    assert snapshot_label("cboe", tmp_path) == pinned["cboe"]
    assert snapshot_label("french", tmp_path) == pinned["french"]
    assert snapshot_label("kaggle", tmp_path) == pinned["kaggle"]
