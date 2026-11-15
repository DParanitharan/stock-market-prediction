"""Fold-local preprocessing and L2 logistic regression."""

from typing import Protocol, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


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


def log_loss(y: pd.Series, probability: pd.Series) -> float:
    """Binary log loss; smaller is better."""
    target = y.to_numpy(dtype=float)
    p = np.clip(probability.to_numpy(dtype=float), 1e-12, 1 - 1e-12)

    return float(-np.mean(target * np.log(p) + (1 - target) * np.log(1 - p)))


def mcc(y: pd.Series, prediction: pd.Series) -> float:
    """Matthews correlation coefficient."""
    target = y.to_numpy(dtype=int)
    predicted = prediction.to_numpy(dtype=int)

    tp = float(((target == 1) & (predicted == 1)).sum())
    tn = float(((target == 0) & (predicted == 0)).sum())
    fp = float(((target == 0) & (predicted == 1)).sum())
    fn = float(((target == 1) & (predicted == 0)).sum())

    denominator = float(np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))

    return (tp * tn - fp * fn) / denominator if denominator else 0.0
