"""Build the processed model table from development data, with its audit."""

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from stockpred.data import development, splits
from stockpred.data.snapshot import Interim, raw_origin, write_interim
from stockpred.eda.design import auc, collinearity
from stockpred.features.panel import settings
from stockpred.features.table import BASELINE_INPUTS, model_table, validate
from stockpred.utils.paths import AUDIT_DIR, CONFIG_DIR, DATA_DIR

INPUTS = [("nyse_calendar", "sessions"), ("kaggle", "prices"), ("cboe", "vix")]
CONFIGS = ["data.yaml", "splits.yaml", "features.yaml"]


def leakage_check(training: pd.DataFrame, columns: list[str], bounds: list[float]) -> pd.Series:
    """Single-input AUC on training rows; raise if any falls outside `bounds`."""
    scores = pd.Series({c: auc(training[c], training["label"]) for c in columns})
    outside = scores[(scores < bounds[0]) | (scores > bounds[1])]
    if len(outside):
        raise ValueError(f"Possible leak, AUC outside {bounds}: {outside.round(3).to_dict()}")
    return scores


def checks(training: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    features = config["model_features"]
    scores = leakage_check(training, features + BASELINE_INPUTS, config["auc_bounds"])
    vif, kappa, _ = collinearity(training[features])
    return {
        "rows": len(training),
        "single_input_auc": scores.round(4).to_dict(),
        "vif": vif.round(3).to_dict(),
        "condition_number": round(kappa, 3),
    }


def build_features(audit_dir: Path = AUDIT_DIR) -> Path:
    data = development.load()
    config = settings()
    split_config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    start = splits.year_start(data.calendar, split_config["train_start_year"])
    table, dropped = model_table(
        data.close,
        data.open_,
        data.volume,
        data.first_dates,
        data.calendar,
        data.vix,
        config,
        split_config["horizon"],
        start,
    )
    table["ticker"] = table["ticker"].astype("category")
    validate(table, data.vault, config)

    training = table[table["date"].isin(splits.make_folds(data.calendar)[0].train)]
    origin = raw_origin(DATA_DIR, *(development.interim(*i).parent for i in INPUTS)) | {
        "configs": {c: hashlib.sha256((CONFIG_DIR / c).read_bytes()).hexdigest() for c in CONFIGS}
    }
    audit = {
        "rows": len(table),
        "first_date": table["date"].min().strftime("%Y-%m-%d"),
        "last_date": table["date"].max().strftime("%Y-%m-%d"),
        "rows_per_year": {
            str(y): int(n) for y, n in table.groupby(table["date"].dt.year).size().items()
        },
        "dropped": dropped,
        "fold_1_training": checks(training, config),
    }
    return write_interim(
        DATA_DIR / "processed" / "features" / "dev",
        Interim({"features": table}, origin, audit),
        audit_dir / "features_dev.json",
        data.vault,
    )
