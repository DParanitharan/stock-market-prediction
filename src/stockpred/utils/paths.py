"""Repository paths, resolved from this file so they work from any working directory."""

from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_DIR / "data"
CONFIG_DIR = REPO_DIR / "configs"
ARTIFACT_DIR = REPO_DIR / "artifacts"
AUDIT_DIR = REPO_DIR / "reports" / "audits"
TABLE_DIR = REPO_DIR / "reports" / "tables"
FIGURE_DIR = REPO_DIR / "reports" / "figures"
