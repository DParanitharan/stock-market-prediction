import subprocess
from typing import Any

import pytest

from stockpred.utils.provenance import CODE_DIRS, code_version


@pytest.mark.parametrize(("status", "changed"), [("", False), (" M src/stockpred/x.py\n", True)])
def test_code_version_records_the_commit_and_uncommitted_code(
    monkeypatch: pytest.MonkeyPatch, status: str, changed: bool
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        stdout = "abc123\n" if "rev-parse" in command else status
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(subprocess, "run", run)

    assert code_version() == {"commit": "abc123", "uncommitted_changes": changed}
    assert commands[1][-len(CODE_DIRS) :] == list(CODE_DIRS)


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.CalledProcessError(128, "git")]
)
def test_code_version_without_git_is_unknown(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise error

    monkeypatch.setattr(subprocess, "run", run)

    assert code_version() == {"commit": "unknown"}
