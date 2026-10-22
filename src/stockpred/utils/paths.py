"""Repository paths, resolved from this file so they work from any working directory."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
