import numpy as np
import pandas as pd

from stockpred.data import development
from stockpred.data.splits import Fold, make_folds, read_development
from stockpred.models.baselines import Model
from stockpred.utils.paths import DATA_DIR


def load() -> tuple[pd.DataFrame, list[Fold]]:
    # Load the development table and the folds for walk-forward evaluation.
    calendar_path = development.interim("nyse_calendar", "sessions")

    sessions = pd.DatetimeIndex(pd.read_parquet(calendar_path, columns=["session"])["session"])

    table = read_development(
        DATA_DIR / "processed" / "features" / "dev" / "features.parquet",
        sessions,
    )

    folds = make_folds(sessions)
    return table, folds


def score_folds(
    model: Model,
    table: pd.DataFrame,
    folds: list[Fold],
) -> pd.DataFrame:
    # Score a model on each fold,
    # returning a DataFrame with columns:
    # date, ticker, fold, score, prediction.
    results: list[pd.DataFrame] = []

    for fold in folds:
        train = table.loc[table["date"].isin(fold.train)]
        scored = table.loc[table["date"].isin(fold.scored)]

        base_rate = float(train["label"].mean())

        scores = np.asarray(
            model.fit_predict(train, scored),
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
