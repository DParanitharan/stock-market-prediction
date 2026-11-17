import numpy as np
import pandas as pd

from stockpred.models.baselines import (
    BASELINES,
    intercept_only,
    majority,
    momentum,
    moving_average,
    reversal,
)


def test_majority() -> None:
    scored = pd.DataFrame(index=range(2))

    train_low = pd.DataFrame({"label": [0] * 51 + [1] * 49})
    train_equal = pd.DataFrame({"label": [0, 1]})

    np.testing.assert_array_equal(majority(train_low, scored), [0.0, 0.0])
    np.testing.assert_array_equal(majority(train_equal, scored), [1.0, 1.0])


def test_intercept_only() -> None:
    train = pd.DataFrame({"label": [0, 1, 1, 1]})
    scored = pd.DataFrame(index=range(3))

    np.testing.assert_array_equal(intercept_only(train, scored), [0.75, 0.75, 0.75])


def test_rule_baselines() -> None:
    train = pd.DataFrame({"label": [0, 1]})
    scored = pd.DataFrame(
        {
            "excess_21_250": [0.10, -0.05, 0.0],
            "excess_1_5": [-0.02, 0.03, 0.0],
            "relative_ma_gap": [0.04, -0.01, 0.0],
        }
    )

    np.testing.assert_allclose(momentum(train, scored), [0.10, -0.05, 0.0])
    np.testing.assert_allclose(reversal(train, scored), [0.02, -0.03, 0.0])
    np.testing.assert_allclose(moving_average(train, scored), [0.04, -0.01, 0.0])


def test_training_labels_only() -> None:
    train = pd.DataFrame({"label": [0, 1, 1]})
    scored = pd.DataFrame({"label": [0, 0, 0]})
    changed = pd.DataFrame({"label": [1, 1, 1]})

    for model in (majority, intercept_only):
        np.testing.assert_array_equal(model(train, scored), model(train, changed))


def test_baseline_registry() -> None:
    assert [model.name for model in BASELINES] == [
        "majority",
        "intercept_only",
        "momentum",
        "reversal",
        "moving_average",
    ]

    assert [model.probabilistic for model in BASELINES] == [False, True, False, False, False]
