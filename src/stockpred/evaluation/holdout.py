"""The final evaluation. It refits the frozen models, scores the test period once and reports Tier 1
and Tier 2 by the rules in the README. Only this module and the diagnosis that explains its results
read the vault."""

import hashlib
import json
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from sklearn.metrics import f1_score, precision_score, recall_score

from stockpred.data import development, splits
from stockpred.data.snapshot import raw_origin
from stockpred.data.splits import Fold
from stockpred.evaluation import bootstrap, strategy
from stockpred.evaluation.metrics import daily_rank_correlation, fold_metrics
from stockpred.evaluation.walk_forward import FEATURES, score_folds, selected
from stockpred.features.panel import settings
from stockpred.features.table import model_table, validate
from stockpred.models import Model, gradient_boosting, logistic_l2, mlp, random_forest
from stockpred.models.baselines import BASELINES
from stockpred.models.ensemble import KEYS, MEMBERS, frozen_stack, mean_ensemble
from stockpred.utils.paths import ARTIFACT_DIR, AUDIT_DIR, CONFIG_DIR, DATA_DIR
from stockpred.utils.provenance import code_version
from stockpred.utils.report import MUTED, save_figure, save_table

HEADLINE = "ensemble_mean"
TIER_1_BASELINES = [
    "majority",
    "intercept_only",
    "momentum",
    "reversal",
    "moving_average",
    "logistic_l2_plain",
]
CONSTANT = ["majority", "intercept_only"]  # one score per day, so they cannot rank stocks
EVALUATIONS = ["final", "refit"]  # the main result, then the retrain through 2016 scoring 2017
INPUTS = [
    ("nyse_calendar", "sessions"),
    ("kaggle", "prices"),
    ("cboe", "vix"),
    ("french", "factors"),
]
CONFIGS = ["data.yaml", "splits.yaml", "features.yaml"]
JOINED = ["label", "excess", "log_dollar_volume_rank", "vix"]
CELLS = [("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0), ("tp", 1, 1)]  # (name, label, call)


class Vault(NamedTuple):
    table: pd.DataFrame  # the model table from 2010 to the last signal date
    calendar: pd.DatetimeIndex
    folds: dict[str, Fold]
    open_: pd.DataFrame
    close: pd.DataFrame
    factors: pd.DataFrame


class Scoring(NamedTuple):
    """The fold, base rate, VIX cut and dates that one evaluation is scored against."""

    data: Vault
    fold: Fold
    base_rate: float
    calm: float
    dates: pd.DatetimeIndex


class Results(NamedTuple):
    metrics: pd.DataFrame
    intervals: pd.DataFrame
    verdict: pd.DataFrame
    slices: pd.DataFrame
    daily: pd.DataFrame
    deciles: pd.DataFrame
    reliability: pd.DataFrame
    misses: pd.DataFrame
    strategy: pd.DataFrame
    weeks: pd.DataFrame
    predictions: pd.DataFrame
    counts: dict[str, Any]


def same_as_development(table: pd.DataFrame, development_table: pd.DataFrame) -> None:
    """The vault build must reproduce every development row, or the two came from different code."""
    overlap = table[table["date"] <= development_table["date"].max()].reset_index(drop=True)
    expected = development_table[overlap.columns].reset_index(drop=True)
    overlap["ticker"] = overlap["ticker"].astype(str)
    expected["ticker"] = expected["ticker"].astype(str)
    try:
        pd.testing.assert_frame_equal(overlap, expected, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("The vault build does not reproduce the development table.") from error


def open_vault() -> Vault:
    """Every input up to the last price date, built by the same code as the development table."""
    path = development.interim("nyse_calendar", "sessions")
    calendar = pd.DatetimeIndex(pd.read_parquet(path, columns=["session"])["session"])
    config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    end = pd.Timestamp(config["last_price_date"])
    prices = pd.read_parquet(development.interim("kaggle", "prices"), filters=[("date", "<=", end)])
    vix = pd.read_parquet(development.interim("cboe", "vix"), filters=[("date", "<=", end)])
    close, open_, volume, first_dates = development.panels(prices, calendar[calendar <= end])
    features = settings()
    start = splits.year_start(calendar, config["train_start_year"])
    table, _ = model_table(
        close, open_, volume, first_dates, calendar, vix, features, config["horizon"], start
    )
    validate(table, end + pd.Timedelta(days=1), features)
    same_as_development(table, splits.read_development(FEATURES / "features.parquet", calendar))
    factors = pd.read_parquet(development.interim("french", "factors")).set_index("date")
    folds = {fold.name: fold for fold in splits.make_folds(calendar, include_vault=True)}
    return Vault(table, calendar, folds, open_, close, factors)


def gradient_boosting_trees(data: Vault) -> dict[str, int]:
    """The tree count for each fit, by the rule fixed before the test: the last validation fold's
    best count scaled by the training rows. On the main fit it must give the count the tuner
    saved."""
    params = selected("gradient_boosting")
    tuning = pd.read_csv(ARTIFACT_DIR / "gradient_boosting" / "tuning_results.csv")
    grid = gradient_boosting.GRID
    candidate = grid.index({key: params[key] for key in grid[0]})
    last = [name for name in data.folds if name.startswith("fold_")][-1]
    rows = {name: int(data.table["date"].isin(f.train).sum()) for name, f in data.folds.items()}
    best = gradient_boosting.last_best(tuning, candidate, last)
    trees = {name: gradient_boosting.scaled(best, rows[name], rows[last]) for name in EVALUATIONS}
    if trees["final"] != params["final_max_iter"]:
        raise ValueError("The tree-count rule no longer gives the saved final count.")
    return trees


def frozen_models(trees: int) -> list[Model]:
    """The tuned models and every baseline, with the settings saved in their audits."""
    return [
        logistic_l2.model(selected("logistic_l2")),
        random_forest.model(selected("random_forest")),
        gradient_boosting.model({**selected("gradient_boosting"), "max_iter": trees}),
        mlp.model(selected("mlp")),
        logistic_l2.model(selected("logistic_l2_plain")),
        *BASELINES,
    ]


def score(models: list[Model], table: pd.DataFrame, fold: Fold) -> dict[str, pd.DataFrame]:
    """Every model's predictions on the fold, then both ensembles from the members' predictions."""
    predictions = {model.name: score_folds(model, table, [fold]) for model in models}
    members = predictions[MEMBERS[0]][KEYS].assign(
        **{name: predictions[name]["score"].to_numpy() for name in MEMBERS}
    )
    stack = selected("ensemble_stacked")["final_weights"]
    for ensemble in (mean_ensemble(members), frozen_stack(members, stack)):
        predictions[ensemble.name] = score_folds(ensemble, table, [fold])
    return predictions


def hit_gain(day: pd.DataFrame) -> float:
    """The share of the day's top 10% that beat SPY, minus the day's overall share."""
    weights = strategy.top_weights(day["score"]).to_numpy()
    labels = day["label"].to_numpy(dtype=float)
    return float(np.dot(weights, labels) - labels.mean())


def daily(scored: pd.DataFrame) -> pd.DataFrame:
    """The rank correlation of score and excess return, and the top-10% hit rate gain, per date."""
    gain = scored.groupby("date")[["score", "label"]].apply(hit_gain)
    frame = pd.DataFrame({"rank_correlation": daily_rank_correlation(scored), "top_10_gain": gain})
    return frame.sort_index()


def model_metrics(
    prediction: pd.DataFrame, scored: pd.DataFrame, day: pd.DataFrame, s: Scoring, flag: bool
) -> dict[str, Any]:
    """The pooled metrics, the hit rate and the confusion matrix with its precision, recall, F1."""
    pooled = fold_metrics(prediction, s.data.table, [s.fold], flag).iloc[0]
    values = {str(key): value for key, value in pooled.items()}
    y, call = scored["label"], scored["prediction"]
    return {
        **values,
        "top_10_gain": day["top_10_gain"].mean(),
        "precision": precision_score(y, call, zero_division=0),
        "recall": recall_score(y, call, zero_division=0),
        "f1": f1_score(y, call, zero_division=0),
        **{name: int(((y == t) & (call == c)).sum()) for name, t, c in CELLS},
    }


def slice_metrics(
    prediction: pd.DataFrame, scored: pd.DataFrame, s: Scoring, flag: bool
) -> pd.DataFrame:
    """Metrics for the README slices (each year, the 500 most-traded stocks and the rest, calm and
    volatile). A slice with no rows, as 2017 may have no day above the VIX cut, is kept with zero
    rows."""
    years = {str(y): scored["date"].dt.year == y for y in sorted(scored["date"].dt.year.unique())}
    masks = years | {
        "top_500": scored["log_dollar_volume_rank"] > 0,
        "rest": scored["log_dollar_volume_rank"] <= 0,
        "calm": scored["vix"] <= s.calm,
        "volatile": scored["vix"] > s.calm,
    }
    rows: list[dict[str, Any]] = []
    for name, mask in masks.items():
        if not mask.any():
            rows.append({"slice": name, "rows": 0})
            continue
        values = fold_metrics(prediction[mask.to_numpy()], s.data.table, [s.fold], flag).iloc[0]
        kept = values[["rows", "auc", "log_loss_gain", "rank_correlation"]]
        rows.append(
            {
                "slice": name,
                **{str(key): value for key, value in kept.items()},
                "top_10_gain": daily(scored[mask])["top_10_gain"].mean(),
            }
        )
    return pd.DataFrame(rows)


def deciles(scored: pd.DataFrame) -> pd.DataFrame:
    """Share beating SPY and mean excess return by each day's score decile."""
    decile = pd.Series(np.ceil(10 * scored.groupby("date")["score"].rank(pct=True)), name="decile")
    return (
        scored.groupby(decile.astype(int))
        .agg(rows=("label", "size"), hit_rate=("label", "mean"), mean_excess=("excess", "mean"))
        .reset_index()
    )


def reliability(scored: pd.DataFrame) -> pd.DataFrame:
    """Mean predicted probability against the observed share, in deciles of p."""
    bin_ = pd.Series(np.ceil(10 * scored["score"].rank(pct=True)), name="bin")
    return (
        scored.groupby(bin_.astype(int))
        .agg(
            rows=("label", "size"),
            mean_probability=("score", "mean"),
            observed_rate=("label", "mean"),
        )
        .reset_index()
    )


def misses(scored: pd.DataFrame) -> pd.DataFrame:
    """The 20 most confident wrong calls each way."""
    up = scored[(scored["prediction"] == 1) & (scored["label"] == 0)].nlargest(20, "score")
    down = scored[(scored["prediction"] == 0) & (scored["label"] == 1)].nsmallest(20, "score")
    both = [up.assign(direction="false_positive"), down.assign(direction="false_negative")]
    return pd.concat(both)[["direction", "date", "ticker", "score", "excess"]]


def per_model(
    prediction: pd.DataFrame, flag: bool, s: Scoring
) -> tuple[dict[str, Any], bootstrap.DateStats, dict[str, pd.DataFrame]]:
    """One model's metrics, bootstrap sums and tables. Its rows must all have an outcome."""
    scored = prediction.merge(s.data.table[[*KEYS, *JOINED]], on=KEYS, how="left")
    if scored["label"].isna().any():
        raise ValueError("Some scored rows have no outcome.")
    day = daily(scored)
    tables = {
        "slices": slice_metrics(prediction, scored, s, flag),
        "daily": day.rename_axis("date").reset_index(),
        "deciles": deciles(scored),
        **({"reliability": reliability(scored), "misses": misses(scored)} if flag else {}),
    }
    stats = bootstrap.date_stats(scored, day, s.dates, s.base_rate, flag)
    return model_metrics(prediction, scored, day, s, flag), stats, tables


def verdict(intervals: pd.DataFrame, slices: pd.DataFrame) -> pd.DataFrame:
    """Tier 1: the headline beats a baseline when the interval of its lead in daily rank
    correlation lies above zero and the lead is positive in every slice that has rows. A
    constant baseline cannot rank, so the headline's own interval and values are used against it."""
    rank = intervals[(intervals["metric"] == "rank_correlation") & (intervals["model"] == HEADLINE)]
    present = slices[slices["rows"] > 0]
    by_slice = present.pivot(index="slice", columns="model", values="rank_correlation")
    rows = []
    for baseline in TIER_1_BASELINES:
        constant = baseline in CONSTANT
        row = rank[rank["comparator"] == ("" if constant else baseline)].iloc[0]
        leads = by_slice[HEADLINE] - (0 if constant else by_slice[baseline])
        rows.append(
            {
                "baseline": baseline,
                "rule": "own interval" if constant else "difference",
                "estimate": row["estimate"],
                "lower_95": row["lower_95"],
                "upper_95": row["upper_95"],
                "weakest_slice": leads.idxmin(),
                "weakest_slice_lead": leads.min(),
                "passed": bool(row["lower_95"] > 0 and (leads > 0).all()),
            }
        )
    return pd.DataFrame(rows)


def check_estimates(metrics: pd.DataFrame, intervals: pd.DataFrame) -> None:
    """The bootstrap's full-sample values must equal the pooled metrics, or one of them is wrong."""
    own = intervals[intervals["comparator"] == ""]
    found = own.pivot(index="model", columns="metric", values="estimate")
    expected = metrics.set_index("model").loc[found.index, found.columns]
    if not np.allclose(found, expected, rtol=0, atol=1e-9, equal_nan=True):
        raise ValueError("Bootstrap estimates differ from the pooled metrics.")


def scoring(name: str, data: Vault) -> Scoring:
    fold = data.folds[name]
    train = data.table[data.table["date"].isin(fold.train)]
    dates = pd.DatetimeIndex(fold.scored)
    if not (np.diff(data.calendar.get_indexer(dates)) == 1).all():
        raise ValueError("Scored dates are not consecutive sessions, so blocks would not be.")
    calm = float(train.groupby("date")["vix"].first().median())
    return Scoring(data, fold, float(train["label"].mean()), calm, dates)


def evaluate(name: str, data: Vault, trees: int) -> Results:
    s = scoring(name, data)
    models = frozen_models(trees)
    predictions = score(models, data.table, s.fold)
    probabilistic = {m.name: m.probabilistic for m in models} | dict.fromkeys(
        [HEADLINE, "ensemble_stacked"], True
    )
    found = {model: per_model(p, probabilistic[model], s) for model, p in predictions.items()}
    metrics = pd.DataFrame([{"model": model, **row} for model, (row, _, _) in found.items()])
    intervals = bootstrap.intervals({model: f[1] for model, f in found.items()}, HEADLINE)
    check_estimates(metrics, intervals)
    tables = {
        key: pd.concat(
            [t[key].assign(model=model) for model, (_, _, t) in found.items() if key in t],
            ignore_index=True,
        )
        for key in ("slices", "daily", "deciles", "reliability", "misses")
    }
    summary, weeks, counts = strategy.report(
        predictions, data.calendar, s.fold.scored, (data.open_, data.close), data.factors
    )
    tier_1 = verdict(intervals, tables["slices"])
    counts |= {
        "train_rows": int(data.table["date"].isin(s.fold.train).sum()),
        "scored_rows": int(metrics["rows"].iloc[0]),
        "first_scored": f"{s.dates[0]:%Y-%m-%d}",
        "last_scored": f"{s.dates[-1]:%Y-%m-%d}",
        "train_base_rate": s.base_rate,
        "calm_vix_cut": s.calm,
        "gradient_boosting_trees": trees,
        "tier_1_passed": bool(tier_1["passed"].all()),
    }
    long = pd.concat([p.assign(model=m) for m, p in predictions.items()], ignore_index=True)
    return Results(
        metrics,
        intervals,
        tier_1,
        tables["slices"],
        tables["daily"],
        tables["deciles"],
        tables["reliability"],
        tables["misses"],
        summary,
        weeks,
        long,
        counts,
    )


def reliability_figure(table: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (name, rows) in zip(axes.flat, table.groupby("model", sort=False), strict=False):
        ax.axline((0.5, 0.5), slope=1, color=MUTED, linestyle="--", linewidth=1)
        ax.plot(rows["mean_probability"], rows["observed_rate"], marker="o", markersize=4)
        ax.set_title(str(name).replace("_", " "))
    figure.supxlabel("Mean predicted probability (deciles of p)")
    figure.supylabel("Share that beat SPY")
    return figure


def write(results: dict[str, Results]) -> None:
    """Tables and the figure to reports/, the settings and verdicts to the audit, and every
    prediction to artifacts/holdout/."""
    for field in Results._fields[:-2]:
        frame = pd.concat([getattr(r, field).assign(evaluation=n) for n, r in results.items()])
        save_table(frame.set_index("evaluation"), f"holdout_{field}")
    save_figure(reliability_figure(results["final"].reliability), "holdout_reliability")
    folder = ARTIFACT_DIR / "holdout"
    folder.mkdir(parents=True, exist_ok=True)
    predictions = [r.predictions.assign(evaluation=n) for n, r in results.items()]
    pd.concat(predictions).to_parquet(folder / "predictions.parquet", index=False)
    configs = {c: hashlib.sha256((CONFIG_DIR / c).read_bytes()).hexdigest() for c in CONFIGS}
    origin = raw_origin(DATA_DIR, *(development.interim(*i).parent for i in INPUTS))
    audit = {
        "origin": origin | {"configs": configs},
        "code": code_version(),
        "settings": {n: selected(n) for n in [*MEMBERS, "logistic_l2_plain", "ensemble_stacked"]},
        "bootstrap": {
            "block": bootstrap.BLOCK,
            "replicates": bootstrap.REPLICATES,
            "seed": bootstrap.SEED,
        },
        "evaluations": {
            n: {**r.counts, "verdict": json.loads(r.verdict.to_json(orient="records"))}
            for n, r in results.items()
        },
    }
    (AUDIT_DIR / "holdout.json").write_text(json.dumps(audit, indent=2) + "\n")


def run() -> dict[str, Results]:
    data = open_vault()
    trees = gradient_boosting_trees(data)
    results = {name: evaluate(name, data, trees[name]) for name in EVALUATIONS}
    write(results)
    return results
