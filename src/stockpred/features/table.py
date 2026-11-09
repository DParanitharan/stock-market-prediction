"""The model table: one row per universe member and signal session."""

from typing import Any

import pandas as pd

from stockpred.data.prices import BENCHMARK
from stockpred.features.panel import log, to_long
from stockpred.features.returns import segment, stock_features
from stockpred.features.universe import universe
from stockpred.labels.excess import excess_returns, labels

BASELINE_INPUTS = ["excess_21_250", "excess_1_5", "relative_ma_gap"]


def member_rows(
    close: pd.DataFrame,
    open_: pd.DataFrame,
    volume: pd.DataFrame,
    first_dates: pd.Series,
    calendar: pd.DatetimeIndex,
    config: dict[str, Any],
    horizon: int,
    start: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membership from `start`, its dollar volume, excess returns, and one row per member with
    stock features, excess return and label. The panels hold the stocks plus the benchmark."""
    stocks = close.columns.drop(BENCHMARK)
    members, dollar_volume = universe(close[stocks], volume[stocks], first_dates, calendar, config)
    members.loc[members.index < start] = False
    excess = excess_returns(open_, close, horizon, BENCHMARK)[stocks]
    rows = stock_features(close[stocks], dollar_volume, members, config)
    target = to_long({"excess": excess, "label": labels(excess)}, members)
    rows[["excess", "label"]] = target[["excess", "label"]].to_numpy()
    return members, dollar_volume, excess, rows


def baseline_inputs(close: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Inputs of the rule baselines, all relative to the benchmark: past-year (skipping the last
    month) and past-week excess log returns, and the log gap between the price relative to the
    benchmark and its moving average."""

    def excess(start: int, end: int) -> pd.DataFrame:
        past = segment(close, start, end, config["max_lookback"])
        return past.sub(past[BENCHMARK], axis=0)

    relative = close.div(close[BENCHMARK], axis=0)
    average = relative.rolling(config["ma_window"], min_periods=config["min_ma_rows"]).mean()
    return {
        "excess_21_250": excess(21, 250),
        "excess_1_5": excess(1, 5),
        "relative_ma_gap": log(relative) - log(average),
    }


def vix_features(vix: pd.DataFrame) -> pd.DataFrame:
    """VIX level and VIX/VIX3M by session. Joined on the signal date, the close of t is used."""
    table = vix.set_index("date")
    return pd.DataFrame({"vix": table["vix"], "vix_vix3m": table["vix"] / table["vix3m"]})


def model_table(
    close: pd.DataFrame,
    open_: pd.DataFrame,
    volume: pd.DataFrame,
    first_dates: pd.Series,
    calendar: pd.DatetimeIndex,
    vix: pd.DataFrame,
    config: dict[str, Any],
    horizon: int,
    start: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Member rows with every model input, baseline input and the label defined, outside the
    excluded signal dates, so every model scores the same rows. Nothing is filled; the second
    value counts what was dropped and why."""
    members, _, _, rows = member_rows(
        close, open_, volume, first_dates, calendar, config, horizon, start
    )
    inputs = to_long(baseline_inputs(close, config), members)
    rows[BASELINE_INPUTS] = inputs[BASELINE_INPUTS].to_numpy()
    rows = rows.join(vix_features(vix), on="date")

    excluded = rows["date"].isin(pd.DatetimeIndex(config["excluded_signal_dates"]))
    needed = [*config["model_features"], *BASELINE_INPUTS, "label"]
    missing = rows.loc[~excluded, needed].isna()
    keep = ~excluded & ~missing.any(axis=1).reindex(rows.index, fill_value=True)
    dropped = {
        "member_rows": len(rows),
        "excluded_signal_dates": int(excluded.sum()),
        "incomplete": int(missing.any(axis=1).sum()),
        "missing_by_column": {c: int(n) for c, n in missing.sum().items()},
    }
    return rows[keep].reset_index(drop=True), dropped


def validate(table: pd.DataFrame, vault: pd.Timestamp, config: dict[str, Any]) -> None:
    """Raise if the model table breaks its contract."""
    problems = {
        "duplicate (date, ticker)": table.duplicated(["date", "ticker"]).any(),
        "missing values": table.isna().any().any(),
        "rank outside [-1, 1]": (table.filter(like="_rank").abs() > 1).any().any(),
        "label other than 0 or 1": not table["label"].isin([0, 1]).all(),
        "date in the vault": (table["date"] >= vault).any(),
        "excluded signal date": table["date"]
        .isin(pd.DatetimeIndex(config["excluded_signal_dates"]))
        .any(),
    }
    failed = [name for name, bad in problems.items() if bad]
    if failed:
        raise ValueError(f"Model table: {', '.join(failed)}")
