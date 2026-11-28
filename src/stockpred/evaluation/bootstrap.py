"""Paired moving-block bootstrap over test dates, with the settings fixed in the README: blocks of
20 consecutive sessions, the same resamples for every model, 2,000 resamples, seed 42 and
percentile intervals."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

BLOCK, REPLICATES, SEED = 20, 2_000, 42
METRICS = ["rank_correlation", "top_10_gain", "log_loss_gain", "auc", "mcc"]

Array = NDArray[np.float64]


class DateStats(NamedTuple):
    """One model's sums per date; any resample of dates gives its pooled metrics from these."""

    rank_correlation: Array  # NaN on a date where it is undefined
    top_10_gain: Array
    rows: Array
    log_loss: Array  # NaN for a model without probabilities
    null_log_loss: Array
    confusion: Array  # (dates, 4): tn, fp, fn, tp
    positives: Array
    pairs: Array  # (dates, dates): see pair_counts


def pair_counts(score: Array, label: Array, day: NDArray[np.int64], dates: int) -> Array:
    """[d, e]: pairs of a positive on date d and a negative on date e where the positive scores
    higher, ties counting half. A resample's AUC is then exact without re-sorting its rows."""
    positive = label == 1
    order = np.argsort(day[~positive], kind="stable")
    negative_day, negative_score = day[~positive][order], score[~positive][order]
    bounds = np.searchsorted(negative_day, np.arange(dates + 1))
    pairs = np.zeros((dates, dates))
    for e in range(dates):
        below = np.sort(negative_score[bounds[e] : bounds[e + 1]])
        low = np.searchsorted(below, score[positive], "left")
        high = np.searchsorted(below, score[positive], "right")
        pairs[:, e] = np.bincount(day[positive], low + 0.5 * (high - low), minlength=dates)
    return pairs


def date_stats(
    scored: pd.DataFrame,
    daily: pd.DataFrame,
    dates: pd.DatetimeIndex,
    base_rate: float,
    probabilistic: bool,
) -> DateStats:
    """`scored` has date, score, prediction and label per row; `daily` the per-date metrics."""
    day = dates.get_indexer(pd.DatetimeIndex(scored["date"]))
    y = scored["label"].to_numpy(dtype=float)
    p = scored["score"].to_numpy(dtype=float)
    call = scored["prediction"].to_numpy(dtype=float)

    def per_date(values: Array) -> Array:
        return np.bincount(day, values, minlength=len(dates))

    eps = np.finfo(float).eps  # the clipping sklearn's log loss applies
    clipped = np.clip(p, eps, 1 - eps)
    loss = -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
    null = -(y * np.log(base_rate) + (1 - y) * np.log(1 - base_rate))
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (label, call): tn, fp, fn, tp
    return DateStats(
        daily["rank_correlation"].reindex(dates).to_numpy(dtype=float),
        daily["top_10_gain"].reindex(dates).to_numpy(dtype=float),
        per_date(np.ones(len(y))),
        per_date(loss) if probabilistic else np.full(len(dates), np.nan),
        per_date(null),
        np.column_stack([per_date(((y == t) & (call == c)).astype(float)) for t, c in cells]),
        per_date(y),
        pair_counts(p, y, day, len(dates)),
    )


def date_weights(dates: int) -> Array:
    """How often each date is drawn in each resample of blocks of consecutive dates."""
    if dates < BLOCK:
        raise ValueError(f"Fewer than {BLOCK} dates to resample.")
    rng = np.random.default_rng(SEED)
    starts = rng.choice(dates - BLOCK + 1, (REPLICATES, -(-dates // BLOCK)))
    drawn = (starts[..., None] + np.arange(BLOCK)).reshape(REPLICATES, -1)[:, :dates]
    return np.stack([np.bincount(row, minlength=dates) for row in drawn]).astype(float)


def pooled(stats: DateStats, weights: Array) -> dict[str, Array]:
    """Each metric for every row of date weights (one row of ones gives the full sample)."""
    with np.errstate(divide="ignore", invalid="ignore"):

        def mean(values: Array) -> Array:
            seen = ~np.isnan(values)
            return np.asarray((weights @ np.where(seen, values, 0)) / (weights @ seen))

        tn, fp, fn, tp = (weights @ stats.confusion).T
        spread = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        positives = weights @ stats.positives
        negatives = weights @ stats.rows - positives
        return {
            "rank_correlation": mean(stats.rank_correlation),
            "top_10_gain": mean(stats.top_10_gain),
            "log_loss_gain": (weights @ (stats.null_log_loss - stats.log_loss))
            / (weights @ stats.rows),
            "auc": ((weights @ stats.pairs) * weights).sum(axis=1) / (positives * negatives),
            # MCC is 0 when a model calls every row the same way, as sklearn reports it.
            "mcc": np.divide(
                tp * tn - fp * fn, spread, out=np.zeros_like(spread), where=spread > 0
            ),
        }


def interval(values: Array) -> tuple[float, float]:
    if np.isnan(values).any():
        return np.nan, np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def intervals(stats: dict[str, DateStats], headline: str) -> pd.DataFrame:
    """95% intervals of each model's metrics and of the headline's lead over each other model,
    every model drawn on the same resampled dates."""
    dates = len(stats[headline].rows)
    weights = date_weights(dates)
    point = {name: pooled(s, np.ones((1, dates))) for name, s in stats.items()}
    drawn = {name: pooled(s, weights) for name, s in stats.items()}
    rows = []
    for metric, name in ((m, n) for m in METRICS for n in stats):
        pairs = [(name, "", point[name][metric], drawn[name][metric])]
        if name != headline:
            lead = point[headline][metric] - point[name][metric]
            pairs.append((headline, name, lead, drawn[headline][metric] - drawn[name][metric]))
        rows += [
            {
                "metric": metric,
                "model": model,
                "comparator": comparator,
                "estimate": float(estimate[0]),
                **dict(zip(("lower_95", "upper_95"), interval(values), strict=True)),
            }
            for model, comparator, estimate, values in pairs
        ]
    return pd.DataFrame(rows)
