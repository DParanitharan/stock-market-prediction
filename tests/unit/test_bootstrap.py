import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, matthews_corrcoef, roc_auc_score

from stockpred.evaluation import bootstrap


@pytest.fixture(autouse=True)
def few_resamples(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bootstrap, "REPLICATES", 50)
    monkeypatch.setattr(bootstrap, "BLOCK", 5)


def sample() -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2016-01-04", periods=30)
    rows = pd.DataFrame({"date": np.repeat(days, 40)})
    rows["score"] = rng.uniform(0.3, 0.7, len(rows)).round(2)  # rounding makes ties
    rows["label"] = (rng.uniform(size=len(rows)) < rows["score"]).astype(float)
    rows["prediction"] = (rows["score"] >= 0.5).astype(int)
    metrics = rng.normal(size=(len(days), 2))
    daily = pd.DataFrame(metrics, index=days, columns=["rank_correlation", "top_10_gain"])
    return rows, daily, days


def test_date_weights_draw_whole_blocks_of_consecutive_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = bootstrap.date_weights(23)

    assert weights.shape == (50, 23)
    assert (weights.sum(axis=1) == 23).all()
    np.testing.assert_array_equal(weights, bootstrap.date_weights(23))
    monkeypatch.setattr(bootstrap, "BLOCK", 23)
    assert (bootstrap.date_weights(23) == 1).all()
    with pytest.raises(ValueError, match="Fewer than"):
        bootstrap.date_weights(22)


def test_pooled_metrics_equal_sklearn_on_the_resampled_rows() -> None:
    rows, daily, days = sample()
    stats = bootstrap.date_stats(rows, daily, days, 0.48, True)
    weights = bootstrap.date_weights(len(days))[:3]

    found = bootstrap.pooled(stats, weights)

    for r, counts in enumerate(weights):
        drawn = pd.concat(
            [
                rows[rows["date"] == d]
                for d, k in zip(days, counts, strict=True)
                for _ in range(int(k))
            ]
        )
        y, p = drawn["label"], drawn["score"]
        gain = log_loss(y, np.full(len(y), 0.48), labels=[0, 1]) - log_loss(y, p, labels=[0, 1])
        assert found["auc"][r] == pytest.approx(roc_auc_score(y, p))
        assert found["log_loss_gain"][r] == pytest.approx(gain)
        assert found["mcc"][r] == pytest.approx(matthews_corrcoef(y, drawn["prediction"]))
        expected = np.average(daily["rank_correlation"], weights=counts)
        assert found["rank_correlation"][r] == pytest.approx(expected)


def test_intervals_pair_models_on_the_same_draws() -> None:
    rows, daily, days = sample()
    stats = bootstrap.date_stats(rows, daily, days, 0.5, True)
    flat_rows = rows.assign(score=0.5, prediction=1)
    flat = bootstrap.date_stats(flat_rows, daily.assign(rank_correlation=np.nan), days, 0.5, True)

    table = bootstrap.intervals({"model": stats, "copy": stats, "flat": flat}, "model")

    lead = table[(table["model"] == "model") & (table["comparator"] == "copy")]
    assert (lead[["estimate", "lower_95", "upper_95"]] == 0).all().all()
    own = table[table["comparator"] == ""].set_index(["metric", "model"])
    assert own.loc[("auc", "flat"), "estimate"] == 0.5
    columns = ["lower_95", "estimate", "upper_95"]
    assert np.isnan(own.loc[("rank_correlation", "flat"), columns].to_numpy(dtype=float)[0])
    low, estimate, high = own.loc[("auc", "model"), columns].to_numpy(dtype=float)
    assert low <= estimate <= high
