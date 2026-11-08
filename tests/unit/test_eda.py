import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from stockpred.eda import coverage, design, moves, regimes, report, returns, target
from stockpred.eda.inputs import check_before_vault

DATES = pd.bdate_range("2015-12-01", periods=8)


def test_vault_dates_in_an_input_are_rejected() -> None:
    check_before_vault(pd.Timestamp("2016-01-04"), pd.Series(DATES))
    with pytest.raises(ValueError, match="vault"):
        check_before_vault(pd.Timestamp("2016-01-04"), pd.Index([pd.Timestamp("2016-01-04")]))


def test_quality_counts_zero_volume_and_flat_days() -> None:
    prices = pd.DataFrame(
        {
            "date": DATES[:2],
            "open": [1.0, 1],
            "high": [1.0, 2],
            "low": [1.0, 1],
            "close": [1.0, 1],
            "volume": [0, 0],
        }
    )
    assert coverage.quality_by_year(prices).iloc[0].tolist() == [1.0, 0.5]


def test_open_checks_compare_with_the_previous_session_close() -> None:
    close = pd.DataFrame({"a": [1.0, 2, 2]}, DATES[:3])
    open_ = pd.DataFrame({"a": [1.0, 1, 3]}, DATES[:3])
    out = coverage.open_checks(close, open_, close.notna())
    assert out["rows"].iloc[0] == 2 and out["open_equals_previous_close"].iloc[0] == 0.5


def test_cohorts_split_on_the_source_cutoff() -> None:
    first = pd.Series(pd.to_datetime(["2001-01-02", "2005-02-25", "2009-01-02"]), ["a", "b", "c"])
    assert coverage.cohort(first).tolist() == [
        "before 2005-02-25",
        "on 2005-02-25",
        "after 2005-02-25",
    ]


def test_universe_summary_reports_size_and_turnover() -> None:
    members = pd.DataFrame({"a": [True, True], "b": [True, False], "c": [False, True]}, DATES[:2])
    dollar_volume = pd.DataFrame(1.0, DATES[:2], ["a", "b", "c"])
    out = coverage.universe_by_year(members, dollar_volume, dollar_volume, window=1)
    assert out["size_min"].iloc[0] == 2 and out["daily_turnover"].iloc[0] == 0.5


def test_moments_are_robust_to_one_outlier() -> None:
    out = returns.moments(pd.Series([1.0, 2, 3, 4, 100]))
    assert out["median"] == 3 and out["robust_sd"] == pytest.approx(1.4826)


def test_autocorrelation_of_an_alternating_series_is_negative() -> None:
    panel = pd.DataFrame({"a": [1.0, -1] * 10})
    assert returns.autocorrelation(panel, range(1, 3), min_obs=5).loc[1, "a"] < -0.9


def test_cross_sectional_correlation_is_one_for_persistent_ranks() -> None:
    panel = pd.DataFrame([[1.0, 2, 3]] * 4, DATES[:4], ["a", "b", "c"])
    mask = panel.notna()
    assert returns.cross_sectional_correlation(panel, mask, range(1, 2)).loc[1] == pytest.approx(1)


def test_dispersion_and_slices() -> None:
    panel = pd.DataFrame([[1.0, 3]], DATES[:1], ["a", "b"])
    assert returns.dispersion(panel, panel.notna())["robust_sd"].iloc[0] == pytest.approx(1.4826)
    slices = returns.liquidity_slices(panel, panel.notna(), top=1)
    assert slices["top 1"].iloc[0].tolist() == [False, True]


def test_base_rate_and_null_log_loss() -> None:
    label = pd.DataFrame({"a": [1.0, 0.0, np.nan]}, DATES[:3])
    assert target.base_rate(label, label.notna()) == 0.5
    assert target.null_log_loss(0.5) == pytest.approx(np.log(2))
    assert target.base_rate_by_year(label, label.notna()).iloc[0] == 0.5


def test_excess_summary_counts_the_central_bins() -> None:
    assert target.excess_summary(pd.Series([0.05, -0.05, 0.2, -0.3]))["share_within_bins"] == 0.5


def test_identical_labels_on_a_date_are_fully_correlated() -> None:
    rng = np.random.default_rng(0)
    day = rng.integers(0, 2, 400).astype(float)
    label = pd.DataFrame(np.repeat(day[:, None], 50, axis=1))
    assert target.same_date_correlation(label, label.notna()) == pytest.approx(1, abs=0.05)
    assert target.label_autocorrelation(label, label.notna(), range(1, 2)).loc[1] < 0.2


def test_large_moves_are_classified() -> None:
    close = pd.DataFrame(
        {
            "shift": [1.0, 10, 10, 10, 10],
            "spike": [1.0, 3, 1, 1, 1],
            "real": [1.0, 2, 2, 2, 2],
            "late": [1.0, 1, 1, 1, 3],
        },
        DATES[:5],
    )
    kinds = moves.large_moves(close).set_index("ticker")["kind"].to_dict()
    assert kinds == {
        "shift": "decimal_shift",
        "spike": "spike",
        "real": "other",
        "late": "not_checkable",
    }


def test_missing_benchmark_dates_and_rows_per_session() -> None:
    window = pd.DataFrame({"a": [0.1, np.nan, 0.2], "spy": [0.0, np.nan, np.nan]}, DATES[:3])
    assert list(moves.missing_benchmark_dates(window, "spy", DATES[:3])) == [DATES[2]]
    assert moves.rows_per_session(window, DATES[:2]).tolist() == [2, 0]


def test_rows_touched_counts_the_window_after_a_move() -> None:
    mask = pd.DataFrame(True, DATES[:4], ["a", "b"])
    hit = pd.DataFrame({"ticker": ["a"], "date": [DATES[1]]})
    assert moves.rows_touched(hit, mask, window=2) == pytest.approx(2 / 8)


def test_feature_effect_reports_raw_z_next_to_rank() -> None:
    features = pd.DataFrame(
        {
            "date": [DATES[0]] * 3,
            "ticker": ["a", "b", "c"],
            "ret_1_1": [0.0, 0.01, 2.0],
            "ret_1_1_rank": [-1.0, 0, 1],
        }
    )
    found = pd.DataFrame({"date": [DATES[0]], "ticker": ["c"], "kind": ["other"]})
    out = moves.feature_effect(found, features)
    assert out.loc["other", "max_abs_rank"] == 1 and out.loc["other", "max_abs_raw_z"] > 100


def test_collinearity_flags_a_near_copy() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    table = pd.DataFrame({"x": x, "copy": x + rng.normal(0, 0.01, 500), "z": rng.normal(size=500)})
    vif, kappa, _ = design.collinearity(table)
    assert vif["copy"] > 100 and vif["z"] < 1.1 and kappa > 1000
    assert design.explained_variance(table).iloc[0] > 0.6


def test_rank_sanity_counts_ties() -> None:
    features = pd.DataFrame({"date": [DATES[0]] * 3, "r": [0.5, 0.5, 1.0]})
    assert design.rank_sanity(features, ["r"]).loc["r", "tied"] == pytest.approx(2 / 3)


def test_vix_ratios() -> None:
    vix = pd.DataFrame(
        {"date": DATES[:1], "vix": [20.0], "vix9d": [10.0], "vix3m": [40.0], "vix6m": [80.0]}
    )
    assert design.vix_ratios(vix).iloc[0].tolist() == [20.0, 0.5, 0.5, 0.5]


def test_auc_and_psi() -> None:
    assert design.auc(pd.Series([1.0, 2, 3, 4]), pd.Series([0, 0, 1, 1])) == 1.0
    values = pd.Series(np.arange(100.0))
    assert design.psi(values, values) == pytest.approx(0)
    assert design.psi(values, values + 1000) > 1


def test_logit_by_year_fits_each_year() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    table = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-06-01"] * 200 + ["2011-06-01"] * 200),
            "x": x,
            "label": (x + rng.normal(size=400) > 0).astype(float),
        }
    )
    assert (design.logit_by_year(table, ["x"])["x"] > 0).all()


def test_cutoff_is_the_training_median() -> None:
    vix = pd.Series([10.0, 20, 30, 40], DATES[:4])
    out = regimes.cutoffs(vix, {"f": (DATES[:3], DATES[3:4])})
    assert out.loc["f", "cutoff"] == 20 and out.loc["f", "scored_share_volatile"] == 1


def test_figures_are_written(tmp_path) -> None:
    frame = pd.DataFrame({"a": [1.0, 2], "b": [2.0, 1]})
    figures = [
        report.lines(frame, "t", "x", "y", reference=1),
        report.grouped_bars(frame, "t", "x", "y"),
        report.histogram(frame["a"], "t", "x", log_x=True),
        report.heatmaps({"c": frame.corr()}, "t"),
        report.qq(returns.qq_points(pd.Series(np.arange(50.0)), n=10), "t"),
        report.over_time(frame, "t", "y"),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    assert report.save_figure(figures[0], "x", tmp_path).exists()
    assert report.save_table(frame, "x", tmp_path).exists()
