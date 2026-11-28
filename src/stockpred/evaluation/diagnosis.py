"""Diagnosis of the final test, run after it to explain the results. It reads the test period only
through the final evaluation's loader and saved outputs, refuses inputs that no longer reproduce
them, and nothing it finds may change a model, setting or rule."""

import json
from itertools import product

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from sklearn.metrics import log_loss

from stockpred.evaluation import bootstrap, strategy
from stockpred.evaluation.holdout import (
    CONSTANT,
    EVALUATIONS,
    HEADLINE,
    TIER_1_BASELINES,
    Vault,
    open_vault,
    scoring,
)
from stockpred.evaluation.metrics import daily_rank_correlation
from stockpred.features.panel import settings
from stockpred.models.ensemble import KEYS, MEMBERS
from stockpred.utils.paths import ARTIFACT_DIR, AUDIT_DIR, TABLE_DIR
from stockpred.utils.report import lines, over_time, save_figure, save_table

PROBABILISTIC = [HEADLINE, "ensemble_stacked", *MEMBERS, "logistic_l2_plain"]
RANKERS = [*PROBABILISTIC, "momentum", "reversal", "moving_average"]  # all but the constants
SAVED = ["metrics", "intervals", "verdict", "slices", "strategy"]

Array = NDArray[np.float64]


def rank_correlations(frame: pd.DataFrame, score: str, outcome: str) -> pd.Series:
    """Per date, the Spearman correlation of two columns, defined like the daily rank correlation
    (NaN on a date where either column is constant)."""
    return daily_rank_correlation(frame[["date"]].assign(score=frame[score], excess=frame[outcome]))


def scores() -> pd.DataFrame:
    """Each ranking model's saved score by fold, date and ticker, for validation and the test."""
    columns = ["fold", "date", "ticker", "score"]
    validation = [
        pd.read_parquet(
            ARTIFACT_DIR / "predictions" / m / "predictions.parquet", columns=columns
        ).assign(model=m)
        for m in RANKERS
    ]
    test = pd.read_parquet(
        ARTIFACT_DIR / "holdout" / "predictions.parquet",
        columns=[*columns, "model"],
        filters=[("model", "in", RANKERS)],
    )
    long = pd.concat([*validation, test], ignore_index=True).astype({"ticker": str})
    wide = long.pivot(index=["fold", "date", "ticker"], columns="model", values="score")
    return wide.rename_axis(columns=None).reset_index()


def daily_by_fold(joined: pd.DataFrame) -> pd.DataFrame:
    """Each ranking model's daily rank correlation, by fold and date."""
    folds = {
        fold: pd.DataFrame({m: rank_correlations(rows, m, "excess") for m in RANKERS}).sort_index()
        for fold, rows in joined.groupby("fold")
    }
    return pd.concat(folds, names=["fold", "date"]).rename_axis(columns="model")


def saved_rank_correlations(metrics: pd.DataFrame) -> pd.Series:
    """The rank correlation each validation audit and the final evaluation saved."""
    rows = [
        (fold["fold"], model, fold["rank_correlation"])
        for model in RANKERS
        for fold in json.loads((AUDIT_DIR / f"validation_{model}.json").read_text())["per_fold"]
    ]
    test = metrics[metrics["model"].isin(RANKERS)]
    rows += zip(test["evaluation"], test["model"], test["rank_correlation"], strict=True)
    saved = pd.DataFrame(rows, columns=["fold", "model", "rank_correlation"])
    return saved.set_index(["fold", "model"])["rank_correlation"]


def agrees(found: pd.Series | pd.DataFrame, saved: pd.Series | pd.DataFrame, what: str) -> None:
    """Refuse to explain results the inputs no longer reproduce. Saved tables keep six significant
    digits, so a value below 1 can be off by 5e-7 and a difference of two such values by 1e-6."""
    left, right = found.align(saved)
    if not np.allclose(left.to_numpy(float), right.to_numpy(float), 0, 1e-6, equal_nan=True):
        raise ValueError(f"{what} do not match the final evaluation's saved results.")


def resampled_means(daily: pd.DataFrame, weights: Array) -> Array:
    """Each column's mean over the drawn dates of every resample, skipping undefined days, as the
    final evaluation pools a daily metric."""
    seen = daily.notna().to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return np.asarray((weights @ daily.fillna(0).to_numpy(dtype=float)) / (weights @ seen))


def by_year(daily: pd.DataFrame) -> pd.DataFrame:
    """Each model's mean daily rank correlation by fold and calendar year, with a 95% interval from
    the final evaluation's block bootstrap, and the share of days above zero."""
    years = pd.DatetimeIndex(daily.index.get_level_values("date")).year
    frames = []
    for (fold, year), part in daily.groupby([daily.index.get_level_values("fold"), years]):
        drawn = resampled_means(part, bootstrap.date_weights(len(part)))
        low, high = zip(*(bootstrap.interval(column) for column in drawn.T), strict=True)
        days = part.count()
        frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "year": year,
                    "days": days,
                    "mean": part.mean(),
                    "lower_95": low,
                    "upper_95": high,
                    "share_positive": (part > 0).sum() / days,
                }
            )
        )
    table = pd.concat(frames).rename_axis("model").reset_index()
    return table[table["days"] > 0].set_index(["fold", "year", "model"])


def exposures(joined: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """Mean per-date Spearman correlation of the headline's score with every other model's score
    and each stock input, in validation and in the main test."""
    periods = {
        "validation": joined[joined["fold"].str.startswith("fold_")],
        "test": joined[joined["fold"] == "final"],
    }
    others = [*(m for m in RANKERS if m != HEADLINE), *inputs]
    found = {
        name: {c: rank_correlations(rows, HEADLINE, c).mean() for c in others}
        for name, rows in periods.items()
    }
    return pd.DataFrame(found).rename_axis("compared_with")


def inputs_by_year(table: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """Each stock input's mean daily rank correlation with the 5-day excess return, by year."""
    daily = pd.DataFrame({c: rank_correlations(table, c, "excess") for c in inputs})
    return daily.groupby(pd.DatetimeIndex(daily.index).year).mean().rename_axis("year")


def vix_bands(train: pd.DataFrame, test: pd.DataFrame, calm: float) -> pd.DataFrame:
    """The share of stocks beating SPY in each VIX band, in training and in the test, beside each
    model's mean probability in the test. Each day counts once."""
    # Finer below the calm cut, where most test days fell.
    edges = [0, 11, 12.5, 14, calm, 20, np.inf]
    parts = []
    for name, rows, columns in (
        ("train", train, ["label"]),
        ("test", test, ["label", *PROBABILISTIC]),
    ):
        days = rows.groupby("date").agg(vix=("vix", "first"), **{c: (c, "mean") for c in columns})
        bands = days.groupby(pd.cut(days["vix"], edges), observed=False)
        found = bands[columns].mean().rename(columns={"label": "share"}).assign(days=bands.size())
        parts.append(found.add_prefix(f"{name}_"))
    return pd.concat(parts, axis=1).rename_axis("vix")


def log_loss_split(scored: pd.DataFrame, base_rate: float) -> dict[str, float]:
    """The log-loss gain over the training base rate in three parts: the average level of p, moving
    that level from day to day, and spreading p across the stocks of each day."""
    y = scored["label"].to_numpy(dtype=int)
    p = scored["score"].to_numpy(dtype=float)
    null = log_loss(y, np.full(len(y), base_rate), labels=[0, 1])

    def gain(forecast: Array) -> float:
        return float(null - log_loss(y, forecast, labels=[0, 1]))

    level = gain(np.full(len(y), p.mean()))
    timing = gain(scored.groupby("date")["score"].transform("mean").to_numpy(dtype=float)) - level
    total = gain(p)
    return {"total": total, "level": level, "timing": timing, "within_day": total - level - timing}


def log_loss_parts(joined: pd.DataFrame, base_rates: dict[str, float]) -> pd.DataFrame:
    """The log-loss split of every model with probabilities, by fold."""
    rows = []
    for (fold, part), model in product(joined.groupby("fold"), PROBABILISTIC):
        scored = part[["date", "label"]].assign(score=part[model]).dropna()
        if scored.empty:  # the stacked ensemble has no first fold
            continue
        rows.append({"fold": fold, "model": model, **log_loss_split(scored, base_rates[str(fold)])})
    return pd.DataFrame(rows).set_index(["fold", "model"])


def weekly(weeks: pd.DataFrame, data: Vault) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One evaluation's weekly gross return per portfolio, and the factors over the same weeks."""
    gross = weeks.pivot(index="exit", columns="portfolio", values="gross")
    schedule = weeks.drop_duplicates("exit").sort_values("exit").reset_index(drop=True)
    factors = strategy.compounded(data.factors, schedule, data.calendar)
    return gross, factors.set_axis(pd.DatetimeIndex(schedule["exit"]))


def loadings(gross: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Weekly factor regressions as in the Tier 2 summary. Against the risk-free rate they repeat
    the fixed alpha. Against a benchmark held over the same windows, the night before entry that
    the factors include but the strategy never holds cancels, and so does the risk-free rate."""
    rf = factors["rf"]
    targets = {
        f"{HEADLINE} - rf": gross[HEADLINE] - rf,
        "universe - rf": gross["universe"] - rf,
        "spy_window - rf": gross["spy_window"] - rf,
        f"{HEADLINE} - universe": gross[HEADLINE] - gross["universe"],
        f"{HEADLINE} - spy_window": gross[HEADLINE] - gross["spy_window"],
    }
    rows = []
    for name, target in targets.items():
        fit = strategy.factor_fit(target, factors[strategy.FACTORS])
        rows.append(
            {
                "target": name,
                "alpha_annual": fit.params[0] * strategy.WEEKS_PER_YEAR,
                "alpha_t": fit.tvalues[0],
                **dict(zip(strategy.FACTORS, fit.params[1:], strict=True)),
                **{f"{f}_t": t for f, t in zip(strategy.FACTORS, fit.tvalues[1:], strict=True)},
                "r2": fit.rsquared,
            }
        )
    return pd.DataFrame(rows).set_index("target")


def breakdown(summaries: pd.DataFrame) -> pd.DataFrame:
    """Annual return from holding SPY to the headline after costs, one step at a time: SPY over only
    the held windows, every stock instead of SPY, the headline's picks, then each cost."""
    steps = [("spy_held", 0), ("spy_window", 0), ("universe", 0)]
    steps += [(HEADLINE, cost) for cost in strategy.COSTS_BPS]
    annual = summaries.set_index(["evaluation", "portfolio", "cost_bps"])["annual_return"]
    table = annual.loc[[(e, p, c) for e in EVALUATIONS for p, c in steps]].to_frame()
    return table.assign(change=table.groupby(level="evaluation")["annual_return"].diff())


def power(intervals: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """For each Tier 1 comparison in the main test, the chance that its interval clears zero if the
    headline kept its validation lead. It is a normal approximation from the interval's width and
    ignores the slice condition. A constant baseline counts as zero."""
    validation = daily[daily.index.get_level_values("fold").str.startswith("fold_")].mean()
    lead = validation[HEADLINE] - validation.reindex(TIER_1_BASELINES).fillna(0)
    rank = intervals[
        (intervals["evaluation"] == "final")
        & (intervals["metric"] == "rank_correlation")
        & (intervals["model"] == HEADLINE)
    ].set_index("comparator")
    rows = rank.reindex(["" if b in CONSTANT else b for b in TIER_1_BASELINES])
    z = norm.ppf(0.975)
    error = ((rows["upper_95"] - rows["lower_95"]) / (2 * z)).set_axis(TIER_1_BASELINES)
    table = pd.DataFrame({"standard_error": error, "validation_lead": lead})
    return table.assign(power=norm.cdf(lead / error - z)).rename_axis("baseline")


def verdicts(daily: pd.DataFrame, slices: pd.DataFrame) -> pd.DataFrame:
    """Every ranking model against every Tier 1 baseline under the README rule, on the final
    evaluation's bootstrap draws. A constant baseline cannot rank, so it counts as zero and the
    model's own interval decides, as for the headline."""
    zero = dict.fromkeys(CONSTANT, 0.0)
    daily = daily.assign(**zero)
    drawn = pd.DataFrame(
        resampled_means(daily, bootstrap.date_weights(len(daily))), columns=daily.columns
    )
    point = daily.mean()
    present = slices[slices["rows"] > 0]
    by_slice = present.pivot(index="slice", columns="model", values="rank_correlation")
    by_slice = by_slice[RANKERS].assign(**zero)
    rows = []
    for model, baseline in product(RANKERS, TIER_1_BASELINES):
        if model == baseline:
            continue
        low, high = bootstrap.interval((drawn[model] - drawn[baseline]).to_numpy())
        leads = by_slice[model] - by_slice[baseline]
        rows.append(
            {
                "model": model,
                "baseline": baseline,
                "rule": "own interval" if baseline in CONSTANT else "difference",
                "estimate": point[model] - point[baseline],
                "lower_95": low,
                "upper_95": high,
                "weakest_slice": leads.idxmin(),
                "weakest_slice_lead": leads.min(),
                "passed": bool(low > 0 and (leads > 0).all()),
            }
        )
    return pd.DataFrame(rows)


def ranking_tables(daily: pd.DataFrame, saved: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The daily rank correlation by year and month, the power of the Tier 1 test, and every model's
    verdict, whose headline rows must repeat the official ones. Only the headline's verdict is the
    pre-registered result. The others are exploration."""
    slices = saved["slices"]
    frames = [
        verdicts(daily.loc[[name]].droplevel("fold"), slices[slices["evaluation"] == name]).assign(
            evaluation=name
        )
        for name in EVALUATIONS
    ]
    every = pd.concat(frames).set_index(["evaluation", "model", "baseline"])
    numbers = ["estimate", "lower_95", "upper_95", "weakest_slice_lead", "passed"]
    official = saved["verdict"].set_index(["evaluation", "baseline"])[numbers]
    found = every.xs(HEADLINE, level="model")[numbers]
    agrees(found.astype(float), official.astype(float), "Recomputed verdicts")
    monthly = daily.loc[["final"]].droplevel("fold").resample("ME").mean()
    return {
        "rank_by_year": by_year(daily),
        "rank_by_month": monthly.rename_axis("month"),
        "power": power(saved["intervals"].fillna({"comparator": ""}), daily),
        "every_model": every,
    }


def strategy_tables(data: Vault, summaries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Factor loadings, whose fixed alpha must repeat the official one, the factors' returns over
    the held weeks, the return breakdown and the main test's growth of 1 before costs."""
    weeks = pd.read_csv(TABLE_DIR / "holdout_weeks.csv", parse_dates=["signal", "entry", "exit"])
    held = {name: weekly(weeks[weeks["evaluation"] == name], data) for name in EVALUATIONS}
    fits = pd.concat({name: loadings(*held[name]) for name in EVALUATIONS}, names=["evaluation"])
    fixed = summaries[(summaries["portfolio"] == HEADLINE) & (summaries["cost_bps"] == 0)]
    agrees(
        fits.xs(f"{HEADLINE} - rf", level="target")["alpha_annual"],
        fixed.set_index("evaluation")["alpha_annual"],
        "Weekly returns and factors",
    )
    factor_returns = {
        name: (1 + f).groupby(pd.DatetimeIndex(f.index).year).prod() - 1
        for name, (_, f) in held.items()
    }
    gross = held["final"][0][[HEADLINE, "universe", "spy_window", "spy_held"]]
    return {
        "factor_loadings": fits,
        "factor_returns": pd.concat(factor_returns, names=["evaluation", "year"]),
        "return_breakdown": breakdown(summaries),
        "growth": (1 + gross).cumprod(),
    }


def model_tables(data: Vault, joined: pd.DataFrame, inputs: list[str]) -> dict[str, pd.DataFrame]:
    """What the headline leans on, each input's own record, the VIX bands and the log-loss split."""
    final = scoring("final", data)
    train = data.table[data.table["date"].isin(final.fold.train)]
    base_rates = {name: scoring(name, data).base_rate for name in data.folds}
    return {
        "exposures": exposures(joined, inputs),
        "inputs_by_year": inputs_by_year(data.table, inputs),
        "vix_bands": vix_bands(train, joined[joined["fold"] == "final"], final.calm),
        "log_loss_split": log_loss_parts(joined, base_rates),
    }


def run() -> dict[str, pd.DataFrame]:
    """Every diagnosis table and both figures, written to reports/."""
    data = open_vault()
    inputs = [f for f in settings()["model_features"] if f.endswith("_rank")]
    outcomes = data.table[[*KEYS, "label", "excess", "vix", *inputs]].astype({"ticker": str})
    joined = scores().merge(outcomes, on=KEYS, how="left", validate="many_to_one")
    daily = daily_by_fold(joined)
    saved = {name: pd.read_csv(TABLE_DIR / f"holdout_{name}.csv") for name in SAVED}
    found = daily.groupby(level="fold").mean().stack()
    agrees(found, saved_rank_correlations(saved["metrics"]), "Saved predictions")
    tables = (
        ranking_tables(daily, saved)
        | strategy_tables(data, saved["strategy"])
        | model_tables(data, joined, inputs)
    )
    for name, frame in tables.items():
        save_table(frame, f"diagnosis_{name}")
    names = {HEADLINE: "headline", "spy_window": "SPY, same windows", "spy_held": "SPY held"}
    monthly = tables["rank_by_month"][[HEADLINE, "momentum"]].rename(columns=names)
    title = "Daily rank correlation by month, main test"
    figure = lines(monthly, title, "month", "mean daily rank correlation", 0.0)
    save_figure(figure, "diagnosis_rank_by_month")
    growth = tables["growth"].rename(columns=names)
    figure = over_time(growth, "Growth of 1 before costs, main test", "value")
    save_figure(figure, "diagnosis_growth")
    return tables
