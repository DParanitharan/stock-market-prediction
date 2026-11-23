"""Walk-forward validation shared by every model: load, score, tune, and save with an audit."""

import json
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from stockpred.data import development
from stockpred.data.snapshot import Interim, raw_origin, write_interim
from stockpred.data.splits import Fold, make_folds, read_development, vault_start
from stockpred.evaluation.metrics import fold_metrics, summary
from stockpred.models import Model
from stockpred.utils.paths import ARTIFACT_DIR, AUDIT_DIR, DATA_DIR

FEATURES = DATA_DIR / "processed" / "features" / "dev"


class Inputs(NamedTuple):
    table: pd.DataFrame
    folds: list[Fold]
    vault: pd.Timestamp


def load() -> Inputs:
    """The development table, folds 1-3 and the vault start."""
    calendar_path = development.interim("nyse_calendar", "sessions")

    sessions = pd.DatetimeIndex(pd.read_parquet(calendar_path, columns=["session"])["session"])

    table = read_development(FEATURES / "features.parquet", sessions)
    return Inputs(table, make_folds(sessions), vault_start(sessions))


def score_folds(
    model: Model,
    table: pd.DataFrame,
    folds: list[Fold],
) -> pd.DataFrame:
    """Fit on each fold's training rows and score its scored rows, returning date, ticker, fold,
    score and prediction."""
    results: list[pd.DataFrame] = []

    for fold in folds:
        train = table.loc[table["date"].isin(fold.train)]
        scored = table.loc[table["date"].isin(fold.scored)]

        base_rate = float(train["label"].mean())

        # The scored rows go in without their outcome, so no model can peek at it.
        scores = np.asarray(
            model.fit_predict(train, scored.drop(columns=["label", "excess"], errors="ignore")),
            dtype=np.float64,
        )

        if scores.shape != (len(scored),):
            raise ValueError(
                f"Model {model.name} returned scores of shape {scores.shape}, "
                f"expected {(len(scored),)}"
            )

        if model.probabilistic:
            predictions = (scores >= base_rate).astype(int)
        else:
            predictions = (scores > 0).astype(int)

        result = scored[["date", "ticker"]].copy()
        result["fold"] = fold.name
        result["score"] = scores
        result["prediction"] = predictions

        results.append(result)

    return pd.concat(results, ignore_index=True)


def evaluate(model: Model, data: Inputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation predictions and per-fold metrics of one model."""
    predictions = score_folds(model, data.table, data.folds)
    return predictions, fold_metrics(predictions, data.table, data.folds, model.probabilistic)


def tune(
    make_model: Callable[[dict[str, Any]], Model],
    grid: list[dict[str, Any]],
    data: Inputs,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pick the setting with the lowest mean validation log loss; a tie goes to the earlier one."""
    scores = pd.concat(
        [
            evaluate(make_model(params), data)[1].assign(candidate=i)
            for i, params in enumerate(grid)
        ],
        ignore_index=True,
    )
    means = scores.groupby("candidate")["log_loss"].mean()
    return grid[int(np.nanargmin(means.to_numpy()))], scores


def save(model: Model, data: Inputs, settings: dict[str, Any]) -> pd.DataFrame:
    """Write the validation predictions to artifacts/ and the metrics with the settings to the
    audit."""
    predictions, per_fold = evaluate(model, data)
    audit = {
        "settings": settings,
        "per_fold": json.loads(per_fold.to_json(orient="records")),
        "summary": json.loads(summary(per_fold).to_json(orient="index")),
    }
    write_interim(
        ARTIFACT_DIR / "predictions" / model.name,
        Interim({"predictions": predictions}, raw_origin(DATA_DIR, FEATURES), audit),
        AUDIT_DIR / f"validation_{model.name}.json",
        data.vault,
    )
    return per_fold


def selected(name: str) -> dict[str, Any]:
    """The settings saved in a model's audit, read back for its final fit."""
    audit = json.loads((AUDIT_DIR / f"validation_{name}.json").read_text())
    return dict(audit["settings"])
