"""Which code produced a result, recorded in every audit next to the data it came from."""

import subprocess

from stockpred.utils.paths import REPO_DIR

CODE_DIRS = ("src", "scripts", "configs")


def _git(*args: str) -> str:
    # Without --no-optional-locks, git status may rewrite the index and block a commit meanwhile.
    command = ["git", "--no-optional-locks", *args]
    return subprocess.run(command, cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout


def code_version() -> dict[str, str | bool]:
    """The checked-out commit, and whether src/, scripts/ or configs/ differ from it. Outputs such
    as audits are left out because a run rewrites them. Without git the commit is "unknown"."""
    try:
        commit = _git("rev-parse", "HEAD").strip()
        changes = _git("status", "--porcelain", "--", *CODE_DIRS)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown"}
    return {"commit": commit, "uncommitted_changes": bool(changes)}
