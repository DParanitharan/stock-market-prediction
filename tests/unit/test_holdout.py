from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockpred.data.splits import Fold
from stockpred.evaluation import holdout
from stockpred.evaluation.holdout import CONSTANT, HEADLINE, TIER_1_BASELINES
from stockpred.models import gradient_boosting

RULES = [b for b in TIER_1_BASELINES if b not in CONSTANT]
TRAIN, DAYS = pd.Timestamp("2016-12-01"), pd.bdate_range("2017-01-09", periods=3)


def intervals(leads: dict[str, float], own: float) -> pd.DataFrame:
    rows = [("", own), *leads.items()]
    return pd.DataFrame(
        [
            {
                "metric": "rank_correlation",
                "model": HEADLINE,
                "comparator": comparator,
                "estimate": value,
                "lower_95": value - 0.01,
                "upper_95": value + 0.01,
            }
            for comparator, value in rows
        ]
    )


def slices(behind: float = 0.01) -> pd.DataFrame:
    rows = [
        {"slice": s, "model": m, "rows": 10, "rank_correlation": 0.04 if m == HEADLINE else behind}
        for s in ("2016", "calm")
        for m in [HEADLINE, *TIER_1_BASELINES]
    ]
    table = pd.DataFrame(rows)
    table.loc[table["model"].isin(CONSTANT), "rank_correlation"] = np.nan
    return table


def test_verdict_needs_each_interval_above_zero_and_a_lead_in_every_slice() -> None:
    leads = dict.fromkeys(RULES, 0.02)

    passed = holdout.verdict(intervals(leads, 0.04), slices()).set_index("baseline")

    assert passed["passed"].all()
    assert passed.loc[CONSTANT, "rule"].eq("own interval").all()
    narrow = holdout.verdict(intervals(leads | {"momentum": 0.005}, 0.04), slices())
    assert not narrow.set_index("baseline").loc["momentum", "passed"]
    behind = slices()
    behind.loc[
        (behind["model"] == "reversal") & (behind["slice"] == "calm"), "rank_correlation"
    ] = 0.05
    failed = holdout.verdict(intervals(leads, 0.04), behind).set_index("baseline")
    assert not failed.loc["reversal", "passed"]
    assert failed.loc["reversal", "weakest_slice"] == "calm"
    assert not holdout.verdict(intervals(leads, 0.005), slices())["passed"].iloc[0]


def test_same_as_development_refuses_any_changed_row() -> None:
    development = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-12-22", "2015-12-23"]),
            "ticker": pd.Categorical(["a", "b"]),
            "x": [0.1, 0.2],
        }
    )
    later = pd.DataFrame({"date": [pd.Timestamp("2016-01-04")], "ticker": ["a"], "x": [0.3]})
    full = pd.concat([development.assign(ticker=["a", "b"]), later], ignore_index=True)

    holdout.same_as_development(full, development)

    full.loc[1, "x"] = 0.2000001
    with pytest.raises(ValueError, match="does not reproduce"):
        holdout.same_as_development(full, development)


def test_daily_hit_gain_and_rank_correlation() -> None:
    day = pd.DataFrame(
        {
            "date": pd.Timestamp("2016-01-04"),
            "score": np.arange(20.0),
            "label": [0.0] * 18 + [1.0, 1.0],
            "excess": np.arange(20.0),
        }
    )

    found = holdout.daily(day).iloc[0]

    assert found["rank_correlation"] == pytest.approx(1.0)
    assert found["top_10_gain"] == pytest.approx(1.0 - 0.1)


def test_check_estimates_refuses_a_mismatch() -> None:
    metrics = pd.DataFrame({"model": ["m"], "auc": [0.52], "rank_correlation": [np.nan]})
    table = pd.DataFrame(
        {
            "metric": ["auc", "rank_correlation"],
            "model": "m",
            "comparator": "",
            "estimate": [0.52, np.nan],
        }
    )

    holdout.check_estimates(metrics, table)

    with pytest.raises(ValueError, match="differ"):
        holdout.check_estimates(metrics.assign(auc=0.53), table)


def refit() -> holdout.Scoring:
    """Stocks a and b on one training day and three scored days, with every column joined."""
    table = pd.DataFrame({"date": [TRAIN, TRAIN, *np.repeat(DAYS, 2)], "ticker": ["a", "b"] * 4})
    table["label"] = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    table["excess"] = [-0.1, 0.1, -0.2, 0.2, 0.3, -0.3, -0.1, 0.4]
    table["log_dollar_volume_rank"], table["vix"] = [-1.0, 1.0] * 4, 12.0
    fold = Fold("refit", pd.DatetimeIndex([TRAIN]), DAYS)
    data = holdout.Vault(
        table, DAYS, {"refit": fold}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    )
    return holdout.Scoring(data, fold, 0.5, 16.0, DAYS)


def test_a_slice_without_rows_is_kept_empty_and_left_out_of_the_verdict() -> None:
    s = refit()
    table = s.data.table
    prediction = table[table["date"].isin(DAYS)][["date", "ticker"]].reset_index(drop=True)
    prediction = prediction.assign(fold="refit", score=[0.4, 0.6, 0.7, 0.3, 0.5, 0.6], prediction=1)
    scored = prediction.merge(table, on=["date", "ticker"], how="left")

    found = holdout.slice_metrics(prediction, scored, s, True)

    rows = found.set_index("slice")["rows"]
    assert rows["volatile"] == 0 and rows["calm"] == 6
    empty = slices().assign(rows=lambda t: np.where(t["slice"] == "calm", 0, t["rows"]))
    empty.loc[empty["slice"] == "calm", "rank_correlation"] = np.nan
    leads = dict.fromkeys(RULES, 0.02)
    assert holdout.verdict(intervals(leads, 0.04), empty)["passed"].all()


def test_every_scored_row_needs_an_outcome() -> None:
    prediction = pd.DataFrame(
        {"date": DAYS[0], "ticker": ["a", "c"], "fold": "refit", "score": 0.5, "prediction": 1}
    )

    with pytest.raises(ValueError, match="no outcome"):
        holdout.per_model(prediction, True, refit())


def test_scored_dates_must_be_consecutive_sessions() -> None:
    data = refit().data

    assert holdout.scoring("refit", data).base_rate == 0.5
    gap = data._replace(folds={"refit": Fold("refit", pd.DatetimeIndex([TRAIN]), DAYS[[0, 2]])})
    with pytest.raises(ValueError, match="not consecutive"):
        holdout.scoring("refit", gap)


def test_tree_rule_must_give_the_saved_final_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    days = pd.bdate_range("2013-01-01", periods=4)
    folds = {
        "fold_1": Fold("fold_1", days[:2], days[2:3]),
        "final": Fold("final", days[:3], days[3:]),
        "refit": Fold("refit", days, days[3:]),
    }
    table = pd.DataFrame({"date": np.repeat(days, 10)})
    data = holdout.Vault(table, days, folds, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    (tmp_path / "gradient_boosting").mkdir()
    pd.DataFrame(
        {"candidate": 0, "fold": "fold_1", "max_iter": [10, 20], "log_loss": [0.70, 0.69]}
    ).to_csv(tmp_path / "gradient_boosting" / "tuning_results.csv", index=False)
    saved = {**gradient_boosting.GRID[0], "max_iter": 20, "final_max_iter": 30}
    monkeypatch.setattr(holdout, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(holdout, "selected", lambda name: saved)

    assert holdout.gradient_boosting_trees(data) == {"final": 30, "refit": 40}
    monkeypatch.setattr(holdout, "selected", lambda name: saved | {"final_max_iter": 40})
    with pytest.raises(ValueError, match="tree-count rule"):
        holdout.gradient_boosting_trees(data)
