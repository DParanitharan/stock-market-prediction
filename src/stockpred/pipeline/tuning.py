"""Tune one model on development folds 1-3 and save what it chose."""

from collections.abc import Callable
from typing import Any, NamedTuple

import pandas as pd

from stockpred.evaluation.walk_forward import Inputs, save, tune
from stockpred.models import Model, gradient_boosting, logistic_l2, mlp, random_forest
from stockpred.utils.paths import ARTIFACT_DIR, TABLE_DIR


class Tuner(NamedTuple):
    """A model's grid; `search` is its own stage-by-stage search, None fits every setting."""

    model: Callable[[dict[str, Any]], Model]
    grid: list[dict[str, Any]]
    search: Callable[[Inputs], tuple[dict[str, Any], pd.DataFrame]] | None = None


TUNERS = {
    "logistic_l2": Tuner(logistic_l2.model, logistic_l2.grid(interactions=True)),
    "logistic_l2_plain": Tuner(logistic_l2.model, logistic_l2.grid(interactions=False)),
    "random_forest": Tuner(random_forest.model, random_forest.GRID),
    "gradient_boosting": Tuner(
        gradient_boosting.model, gradient_boosting.GRID, gradient_boosting.search
    ),
    "mlp": Tuner(mlp.model, mlp.GRID, mlp.search),
}


def run(name: str, data: Inputs) -> dict[str, Any]:
    """Pick the setting with the lowest mean validation log loss, then save the tuning table to
    artifacts/, the chosen model's validation predictions and audit, and for logistic regression
    each fold's coefficients to reports/tables/."""
    tuner = TUNERS[name]
    best, scores = tuner.search(data) if tuner.search else tune(tuner.model, tuner.grid, data)
    folder = ARTIFACT_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    scores.join(pd.DataFrame(tuner.grid), on="candidate").to_csv(
        folder / "tuning_results.csv", index=False
    )
    if tuner.model is logistic_l2.model:
        coefficients = logistic_l2.coefficients(best, data.table, data.folds)
        coefficients.to_csv(TABLE_DIR / f"{name}_coefficients.csv", index=False)
    save(tuner.model(best), data, best)
    return best
