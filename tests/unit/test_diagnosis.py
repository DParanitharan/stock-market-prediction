import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from stockpred.evaluation import diagnosis, strategy
from stockpred.evaluation.holdout import CONSTANT, EVALUATIONS, HEADLINE

# Weekdays across a new year, with more than one bootstrap block in each year.
DATES = pd.bdate_range("2016-11-01", "2017-02-28")


def panel(folds: dict[str, pd.DatetimeIndex]) -> pd.DataFrame:
    """Six stocks per fold and date; every ranking model scores the excess return itself."""
    rows = pd.DataFrame(
        [(f, d, f"t{i}") for f, days in folds.items() for d in days for i in range(6)],
        columns=["fold", "date", "ticker"],
    )
    rows["excess"] = np.random.default_rng(0).normal(size=len(rows))
    rows["label"] = (rows["excess"] > 0).astype(int)
    return rows.assign(**dict.fromkeys(diagnosis.RANKERS, rows["excess"]))


def row(table: pd.DataFrame, **keys: object) -> pd.Series:
    """The one row whose columns or index levels hold the given values."""
    flat = table.reset_index()
    return flat[np.logical_and.reduce([flat[k] == v for k, v in keys.items()])].iloc[0]


def test_agrees_refuses_results_the_inputs_no_longer_reproduce() -> None:
    saved = pd.Series([0.041234, np.nan], index=["a", "b"])

    diagnosis.agrees(pd.Series([0.0412345, np.nan], index=["a", "b"]), saved, "Values")
    for found in (pd.Series([0.05, np.nan], index=["a", "b"]), pd.Series([np.nan], index=["b"])):
        with pytest.raises(ValueError, match="do not match"):
            diagnosis.agrees(found, saved, "Values")


def test_daily_rank_correlations_are_kept_apart_by_fold() -> None:
    rows = panel({"fold_1": DATES[:3], "final": DATES[3:5]})
    rows["momentum"] = -rows["excess"]

    daily = diagnosis.daily_by_fold(rows)

    assert daily.columns.name == "model"  # the guard matches saved results on fold and model
    assert list(daily.loc["fold_1"].index) == list(DATES[:3])
    assert list(daily.loc["final"].index) == list(DATES[3:5])
    assert daily[HEADLINE].to_numpy() == pytest.approx(np.ones(5))
    assert daily["momentum"].to_numpy() == pytest.approx(-np.ones(5))


def test_by_year_gives_each_years_mean_with_its_bootstrap_interval() -> None:
    index = pd.MultiIndex.from_product([["final"], DATES], names=["fold", "date"])
    noisy = np.random.default_rng(1).normal(0.02, 0.1, len(DATES))
    daily = pd.DataFrame({"steady": 0.05, "noisy": noisy, "empty": np.nan}, index=index)

    table = diagnosis.by_year(daily)

    steady = row(table, fold="final", year=2016, model="steady")
    assert steady["days"] == 44
    assert (steady["lower_95"], steady["upper_95"]) == pytest.approx((0.05, 0.05))
    found = row(table, fold="final", year=2017, model="noisy")
    assert found["lower_95"] < found["mean"] < found["upper_95"]
    assert found["share_positive"] == pytest.approx((noisy[DATES.year == 2017] > 0).mean())
    assert "empty" not in table.index.get_level_values("model")


def test_exposures_and_input_records_compare_the_right_columns() -> None:
    rows = panel({"fold_1": DATES[:3], "final": DATES[3:6]})
    rows["momentum"] = -rows["excess"]
    rows["x_rank"] = rows["excess"]

    found = diagnosis.exposures(rows, ["x_rank"])

    assert list(found.columns) == ["validation", "test"]
    assert found.loc["momentum"].to_numpy() == pytest.approx([-1, -1])
    assert found.loc["x_rank"].to_numpy() == pytest.approx([1, 1])
    yearly = diagnosis.inputs_by_year(rows, ["x_rank"])
    assert yearly.loc[2016, "x_rank"] == pytest.approx(1)


def test_log_loss_split_separates_level_timing_and_spread_within_a_day() -> None:
    days = np.repeat(pd.bdate_range("2016-01-04", periods=2), 4)
    labels = [1, 1, 1, 0, 0, 0, 0, 1]  # three of four beat SPY, then one of four

    def split(score: list[float]) -> dict[str, float]:
        scored = pd.DataFrame({"date": days, "label": labels, "score": score})
        return diagnosis.log_loss_split(scored, 0.4)

    parts = ["total", "level", "timing", "within_day"]
    assert split([0.4] * 8) == pytest.approx(dict.fromkeys(parts, 0.0))
    level = split([0.5] * 8)
    assert level["level"] > 0
    assert (level["timing"], level["within_day"]) == pytest.approx((0, 0))
    timing = split([0.75] * 4 + [0.25] * 4)
    assert timing["level"] == pytest.approx(level["level"])
    assert timing["timing"] > 0
    assert timing["within_day"] == pytest.approx(0)
    spread = split([0.8, 0.8, 0.8, 0.6, 0.2, 0.2, 0.2, 0.4])
    assert spread["within_day"] > 0
    assert spread["total"] == pytest.approx(sum(spread[p] for p in parts[1:]))


def test_vix_bands_count_each_day_once() -> None:
    def rows(vix: list[float], labels: list[list[int]], p: list[float]) -> pd.DataFrame:
        dates = pd.bdate_range("2016-01-04", periods=len(vix))
        days = zip(dates, vix, labels, p, strict=True)
        frame = pd.DataFrame(
            [(d, v, y, q) for d, v, day, q in days for y in day],
            columns=["date", "vix", "label", "p"],
        )
        return frame.assign(**dict.fromkeys(diagnosis.PROBABILISTIC, frame["p"]))

    train = rows([10, 15, 25], [[1, 0], [1, 1], [0, 0, 0]], [0.5] * 3)
    test = rows([10.5, 10.8, 30], [[1, 1], [0, 0, 0, 0], [1, 0]], [0.6, 0.4, 0.5])

    table = diagnosis.vix_bands(train, test, 16.0)

    assert table["train_days"].tolist() == [1, 0, 0, 1, 0, 1]
    assert table["train_share"].iloc[[0, 3, 5]].tolist() == [0.5, 1.0, 0.0]
    assert table["test_days"].tolist() == [2, 0, 0, 0, 0, 1]
    # Day shares 1 and 0 average to 0.5; pooling the six stocks would give 1/3.
    assert table["test_share"].iloc[0] == pytest.approx(0.5)
    assert table[f"test_{HEADLINE}"].iloc[0] == pytest.approx(0.5)


def test_relative_alpha_keeps_only_the_stock_picking() -> None:
    rng = np.random.default_rng(3)
    weeks = pd.date_range("2016-01-08", periods=150, freq="W-FRI")
    factors = pd.DataFrame(rng.normal(0, 0.02, (150, 6)), weeks, strategy.FACTORS).assign(rf=5e-4)
    night = 1e-3  # inside the factors' weeks, never held by any portfolio
    market = factors["mkt_rf"] + factors["rf"] - night
    universe = market + rng.normal(0, 0.002, 150)
    gross = pd.DataFrame(
        {
            HEADLINE: universe + 5e-4 + rng.normal(0, 5e-4, 150),
            "universe": universe,
            "spy_window": market + rng.normal(0, 0.001, 150),
        }
    )

    alpha = diagnosis.loadings(gross, factors)["alpha_annual"]

    assert alpha[f"{HEADLINE} - universe"] == pytest.approx(5e-4 * 52, rel=0.2)
    assert alpha[f"{HEADLINE} - rf"] < 0  # the night it never held counts against it
    assert alpha["spy_window - rf"] == pytest.approx(-night * 52, rel=0.2)
    difference = alpha[f"{HEADLINE} - rf"] - alpha["universe - rf"]
    assert alpha[f"{HEADLINE} - universe"] == pytest.approx(difference)


def test_breakdown_steps_from_spy_to_the_strategy_after_costs() -> None:
    steps = [("spy_held", 0, 0.2), ("spy_window", 0, 0.15), ("universe", 0, 0.14)]
    steps += [(HEADLINE, 0, 0.08), (HEADLINE, 5, 0.02), (HEADLINE, 10, -0.03), ("mlp", 0, 0.5)]
    summaries = pd.DataFrame(
        [(e, *step) for e in EVALUATIONS for step in steps],
        columns=["evaluation", "portfolio", "cost_bps", "annual_return"],
    )

    final = diagnosis.breakdown(summaries).loc["final"]

    assert final["annual_return"].tolist() == [0.2, 0.15, 0.14, 0.08, 0.02, -0.03]
    assert final["change"].iloc[1:].to_numpy() == pytest.approx([-0.05, -0.01, -0.06, -0.06, -0.05])


def test_power_is_the_chance_the_interval_clears_zero() -> None:
    z = norm.ppf(0.975)
    intervals = pd.DataFrame(
        {
            "evaluation": "final",
            "metric": "rank_correlation",
            "model": HEADLINE,
            "comparator": ["", "momentum", "reversal", "moving_average", "logistic_l2_plain"],
            "lower_95": -0.01 * z,
            "upper_95": 0.01 * z,
        }
    )
    index = pd.MultiIndex.from_product([["fold_1", "final"], DATES[:2]], names=["fold", "date"])
    leads = {"momentum": 0.03, "reversal": 0.0, "moving_average": 0.0, "logistic_l2_plain": 0.03}
    daily = pd.DataFrame({HEADLINE: 0.03, **leads}, index=index)
    daily.loc["final", HEADLINE] = 1.0  # the test's own values must not count

    table = diagnosis.power(intervals, daily)

    assert table["standard_error"].to_numpy() == pytest.approx(np.full(6, 0.01))
    assert table.loc["momentum", "power"] == pytest.approx(0.025)  # no lead: a 2.5% false alarm
    assert table.loc["reversal", "power"] == pytest.approx(norm.cdf(3 - z))
    assert table.loc["majority", "validation_lead"] == pytest.approx(0.03)


def test_every_model_faces_each_baseline_under_the_readme_rule() -> None:
    noise = np.random.default_rng(4).normal(0, 0.01, (len(DATES), len(diagnosis.RANKERS)))
    daily = pd.DataFrame(noise, DATES, diagnosis.RANKERS)
    daily[HEADLINE] += 0.05
    slices = pd.DataFrame(
        [
            {"slice": s, "model": m, "rows": rows, "rank_correlation": 0.05 * (m == HEADLINE)}
            for s, rows in (("2016", 10), ("calm", 10), ("volatile", 0))
            for m in [*diagnosis.RANKERS, *CONSTANT]
        ]
    )

    table = diagnosis.verdicts(daily, slices)

    assert table[table["model"] == HEADLINE]["passed"].all()
    own = row(table, model=HEADLINE, baseline="majority")
    assert own["rule"] == "own interval"
    assert own["estimate"] == pytest.approx(daily[HEADLINE].mean())
    assert not row(table, model="momentum", baseline="reversal")["passed"]
    assert not table["model"].isin(CONSTANT).any()
    assert not (table["model"] == table["baseline"]).any()
    # A lead that is negative in one slice fails, even with its interval above zero.
    behind = (slices["slice"] == "calm") & (slices["model"] == HEADLINE)
    slices.loc[behind, "rank_correlation"] = -0.01
    found = row(diagnosis.verdicts(daily, slices), model=HEADLINE, baseline="momentum")
    assert found["lower_95"] > 0
    assert not found["passed"]
    assert found["weakest_slice"] == "calm"
