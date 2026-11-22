"""Two ensembles of the four tuned models, built from their saved validation predictions."""

import json

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression

from stockpred.evaluation.metrics import fold_metrics
from stockpred.evaluation.walk_forward import Inputs
from stockpred.models.baselines import Model
from stockpred.utils.paths import AUDIT_DIR, REPO_DIR

MEMBERS = ["logistic_l2", "random_forest", "gradient_boosting", "mlp"]
KEYS = ["date", "ticker"]

Array = NDArray[np.float64]


def stored(name: str, data: Inputs) -> pd.DataFrame:
    """A member's saved validation predictions, refused if they no longer reproduce its audit."""
    folder = REPO_DIR / "artifacts" / "predictions" / name
    predictions = pd.read_parquet(folder / "predictions.parquet")
    audit = json.loads((AUDIT_DIR / f"validation_{name}.json").read_text())
    expected = [fold["log_loss"] for fold in audit["per_fold"]]
    found = fold_metrics(predictions, data.table, data.folds, True)["log_loss"].to_numpy()
    if found.shape != (len(expected),) or not np.allclose(found, expected, rtol=0, atol=1e-9):
        raise ValueError(f"Saved predictions of {name} do not match its audit; rerun its tuner.")
    return predictions


def member_scores(data: Inputs) -> pd.DataFrame:
    """One probability column per member, matched on date and ticker."""
    columns = [stored(name, data).set_index(KEYS)["score"].rename(name) for name in MEMBERS]
    scores = pd.concat(columns, axis=1)
    if scores.isna().any().any():
        raise ValueError("The members scored different rows.")
    return scores.reset_index()


def matched(rows: pd.DataFrame, scores: pd.DataFrame) -> Array:
    """The members' probabilities for `rows`, in row order; NaN where none was saved."""
    joined = rows[KEYS].merge(scores, on=KEYS, how="left", validate="one_to_one")
    return joined[MEMBERS].to_numpy(dtype=np.float64)


def complete(rows: pd.DataFrame, scores: pd.DataFrame) -> Array:
    members = matched(rows, scores)
    if np.isnan(members).any():
        raise ValueError("A member has no saved prediction for some scored rows.")
    return members


def weights(rows: pd.DataFrame, scores: pd.DataFrame) -> LinearRegression:
    """Non-negative least squares of the label on the members' probabilities, over the rows that
    have saved predictions: for a scored fold, the validation years before it."""
    members = matched(rows, scores)
    seen = ~np.isnan(members).any(axis=1)
    if not seen.any():
        raise ValueError("No saved predictions to learn the weights from.")
    return LinearRegression(positive=True).fit(members[seen], rows["label"].to_numpy()[seen])


def mean_ensemble(scores: pd.DataFrame) -> Model:
    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> Array:
        return np.asarray(complete(scored, scores).mean(axis=1), dtype=np.float64)

    return Model("ensemble_mean", fit_predict, True)


def bounded(p: Array) -> Array:
    # Least squares is not bounded, so refuse rather than clip.
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("Stacked probabilities fell outside (0, 1).")
    return p


def stacked_ensemble(scores: pd.DataFrame) -> Model:
    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> Array:
        fitted = weights(train, scores)
        return bounded(np.asarray(fitted.predict(complete(scored, scores)), dtype=np.float64))

    return Model("ensemble_stacked", fit_predict, True)


def frozen_stack(scores: pd.DataFrame, fixed: dict[str, float]) -> Model:
    """The stack with the weights frozen from the validation years, for the test period."""
    coefficients = np.array([fixed[name] for name in MEMBERS])

    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> Array:
        return bounded(fixed["intercept"] + complete(scored, scores) @ coefficients)

    return Model("ensemble_stacked", fit_predict, True)


def fold_weights(scores: pd.DataFrame, data: Inputs) -> pd.DataFrame:
    """Stacking weights learned before each scored fold, and the final ones from every validation
    year, which stay frozen for the vault."""
    blocks = {fold.name: data.table[data.table["date"].isin(fold.train)] for fold in data.folds[1:]}
    fits = {name: weights(rows, scores) for name, rows in {**blocks, "final": data.table}.items()}
    return pd.DataFrame(
        [
            {"fit": name, "intercept": fit.intercept_, **dict(zip(MEMBERS, fit.coef_, strict=True))}
            for name, fit in fits.items()
        ]
    )
