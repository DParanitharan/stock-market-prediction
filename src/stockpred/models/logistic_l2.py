"""L2 logistic regression using statsmodels."""

import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf


def prepare_fold(train, valid, features, interactions=True):
    """Fit scaling on training data and apply it to both datasets."""
    train = train.copy()
    valid = valid.copy()

    mean = train[features].mean()
    scale = train[features].std(ddof=0).replace(0, 1)

    train[features] = (train[features] - mean) / scale
    valid[features] = (valid[features] - mean) / scale

    terms = list(features)

    if interactions:
        for table in (train, valid):
            table["vix_x_reversal"] = (
                table["vix"] * table["ret_2_5_rank"]
            )
            table["vix_x_volatility"] = (
                table["vix"] * table["volatility_rank"]
            )

        terms += ["vix_x_reversal", "vix_x_volatility"]

    return train, valid, terms


def fit_l2(train, terms, alpha):
    """Fit binomial logistic regression with an L2 penalty."""
    formula = "label ~ " + " + ".join(terms)

    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Binomial(),
        missing="raise",
    )

    # Penalise feature coefficients, but not the intercept.
    penalty = np.full(len(model.exog_names), alpha, dtype=float)
    penalty[model.exog_names.index("Intercept")] = 0.0

    result = model.fit_regularized(
        method="elastic_net",
        alpha=penalty,
        L1_wt=0.0,
        refit=False,
    )

    if not np.isfinite(result.params).all():
        raise RuntimeError("Model returned non-finite coefficients.")

    return result


def log_loss(y, probability):
    """Binary log loss; lower is better."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(probability), 1e-12, 1 - 1e-12)

    return float(
        -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    )


def mcc(y, prediction):
    """Matthews correlation coefficient."""
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=int)

    tp = float(((y == 1) & (prediction == 1)).sum())
    tn = float(((y == 0) & (prediction == 0)).sum())
    fp = float(((y == 0) & (prediction == 1)).sum())
    fn = float(((y == 1) & (prediction == 0)).sum())

    denominator = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )

    return float((tp * tn - fp * fn) / denominator) if denominator else 0.0