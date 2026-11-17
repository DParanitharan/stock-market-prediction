"""Fold-local preprocessing and L2 logistic regression."""

from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from numpy.typing import NDArray

from stockpred.data.splits import Fold
from stockpred.evaluation.walk_forward import load, save, tune
from stockpred.features.panel import settings
from stockpred.models.baselines import Model
from stockpred.utils.paths import REPO_DIR

ALPHAS = (0.0001, 0.001, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 1.0)


class ModelInfo(Protocol):
    exog_names: list[str]


class LogisticFit(Protocol):
    params: pd.Series
    model: ModelInfo

    def predict(self, exog: pd.DataFrame) -> pd.Series: ...


def prepare_fold(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
    interactions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Learn scaling on training rows and apply it to both datasets."""
    train = train.copy()
    valid = valid.copy()

    mean = train[features].mean()
    scale = train[features].std(ddof=0).replace(0, 1)

    train[features] = (train[features] - mean) / scale
    valid[features] = (valid[features] - mean) / scale

    terms = list(features)

    if interactions:
        for table in (train, valid):
            table["vix_x_reversal"] = table["vix"] * table["ret_2_5_rank"]
            table["vix_x_volatility"] = table["vix"] * table["volatility_rank"]

        terms += ["vix_x_reversal", "vix_x_volatility"]

    return train, valid, terms


def fit_l2(
    train: pd.DataFrame,
    terms: list[str],
    alpha: float,
) -> LogisticFit:
    """Fit L2 logistic regression without penalising the intercept."""
    model = smf.glm(
        formula="label ~ " + " + ".join(terms),
        data=train,
        family=sm.families.Binomial(),
        missing="raise",
    )

    penalty = np.full(len(model.exog_names), alpha, dtype=float)
    penalty[model.exog_names.index("Intercept")] = 0.0

    result = cast(
        LogisticFit,
        model.fit_regularized(
            method="elastic_net",
            alpha=penalty,
            L1_wt=0.0,
            refit=False,
        ),
    )

    if not np.isfinite(result.params).all():
        raise RuntimeError("Non-finite model coefficients.")

    return result


def grid(interactions: bool) -> list[dict[str, Any]]:
    return [{"alpha": alpha, "interactions": interactions} for alpha in ALPHAS]


def fit(
    train: pd.DataFrame, scored: pd.DataFrame, params: dict[str, Any]
) -> tuple[LogisticFit, pd.DataFrame]:
    """Scale on the training rows, fit, and return the fit with the scaled scored rows."""
    features = settings()["model_features"]
    train, scored, terms = prepare_fold(
        train[[*features, "label"]], scored[features], features, params["interactions"]
    )
    return fit_l2(train, terms, params["alpha"]), scored


def model(params: dict[str, Any]) -> Model:
    def fit_predict(train: pd.DataFrame, scored: pd.DataFrame) -> NDArray[np.float64]:
        result, scaled = fit(train, scored, params)
        return np.asarray(result.predict(scaled), dtype=np.float64)

    name = "logistic_l2" if params["interactions"] else "logistic_l2_plain"
    return Model(name, fit_predict, True)


def coefficients(params: dict[str, Any], table: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Coefficients of each fold's fit, on the standardised features."""
    rows = []
    for fold in folds:
        train = table.loc[table["date"].isin(fold.train)]
        result, _ = fit(train, train.iloc[:0], params)
        rows.append(
            pd.DataFrame(
                {"fold": fold.name, "term": result.model.exog_names, "coefficient": result.params}
            )
        )
    return pd.concat(rows, ignore_index=True)


def run(interactions: bool) -> None:
    """Tune alpha on folds 1-3, then save the predictions, audit, tuning table and coefficients."""
    data = load()
    best, scores = tune(model, grid(interactions), data)
    chosen = model(best)
    output = REPO_DIR / "artifacts" / chosen.name
    output.mkdir(parents=True, exist_ok=True)
    scores.join(pd.DataFrame(grid(interactions)), on="candidate").to_csv(
        output / "tuning_results.csv", index=False
    )
    coefficients(best, data.table, data.folds).to_csv(output / "coefficients.csv", index=False)
    save(chosen, data, best)
    print(f"{chosen.name} selected: {best}")
