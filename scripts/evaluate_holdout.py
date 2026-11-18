"""Refit frozen models on development data and evaluate the 2016–2017 holdout."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from stockpred.data import development, splits
from stockpred.evaluation.metrics import fold_metrics
from stockpred.evaluation.walk_forward import FEATURES, selected
from stockpred.features.panel import settings
from stockpred.features.table import model_table, validate
from stockpred.models import gradient_boosting, logistic_l2, mlp, random_forest
from stockpred.models.baselines import BASELINES
from stockpred.models.ensemble import MEMBERS
from stockpred.utils.paths import CONFIG_DIR, REPO_DIR

BLOCK = 20


def inputs():
    config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    end = pd.Timestamp(config["last_price_date"])
    sessions = pd.DatetimeIndex(
        pd.read_parquet(development.interim("nyse_calendar", "sessions"), columns=["session"])[
            "session"
        ]
    )
    fold = next(f for f in splits.make_folds(sessions, include_vault=True) if f.name == "final")
    dev = splits.read_development(FEATURES / "features.parquet", sessions)
    train = dev[dev["date"].isin(fold.train)].copy()
    del dev
    prices = pd.read_parquet(development.interim("kaggle", "prices"), filters=[("date", "<=", end)])
    panels = development.panels(prices, sessions[sessions <= end])
    del prices
    vix = pd.read_parquet(development.interim("cboe", "vix"), filters=[("date", "<=", end)])
    config_features = settings()
    table, _ = model_table(
        *panels, sessions[sessions <= end], vix, config_features, config["horizon"], fold.scored[0]
    )
    test = table[table["date"].isin(fold.scored)].copy()
    validate(test, end + pd.Timedelta(days=1), config_features)
    if train.empty or test.empty or set(test["date"].dt.year) != set(config["vault_years"]):
        raise ValueError("Final training or holdout coverage is incomplete.")
    return train, test, fold


def top_decile_gain(scored):
    count = int(np.ceil(len(scored) / 10))
    cutoff = scored["score"].nlargest(count).iloc[-1]
    above = scored.loc[scored["score"] > cutoff, "label"]
    tied = scored.loc[scored["score"] == cutoff, "label"]
    return (above.sum() + (count - len(above)) * tied.mean()) / count - scored["label"].mean()


def daily(scored):
    records = []
    for date, group in scored.groupby("date", sort=True):
        rank = 0.0
        if group["score"].nunique() > 1 and group["excess"].nunique() > 1:
            rank = group["score"].corr(group["excess"], method="spearman")
        records.append((date, rank, top_decile_gain(group)))
    return pd.DataFrame(records, columns=["date", "rank_correlation", "top_decile_gain"])


def bootstrap(days, calendar, replicates):
    dates = pd.DatetimeIndex(sorted(days["date"].unique()))
    positions = calendar.get_indexer(dates)
    starts = np.flatnonzero(positions[BLOCK - 1:] - positions[:1 - BLOCK] == BLOCK - 1)
    if not len(starts):
        raise ValueError("No complete consecutive 20-session blocks.")
    rng = np.random.default_rng(42)
    sampled = rng.choice(starts, (replicates, int(np.ceil(len(dates) / BLOCK))))
    sample = (sampled[..., None] + np.arange(BLOCK)).reshape(replicates, -1)[:, :len(dates)]
    intervals = []
    for metric in ("rank_correlation", "top_decile_gain"):
        values = days.pivot(index="date", columns="model", values=metric).reindex(dates)
        if values.isna().any().any():
            raise ValueError("Models have different daily metric coverage.")
        resampled = values.to_numpy()[sample].mean(axis=1)
        for first, second in [(name, None) for name in values.columns] + list(
            combinations(values.columns, 2)
        ):
            first_index = values.columns.get_loc(first)
            estimate = values[first].mean()
            draws = resampled[:, first_index]
            if second is not None:
                estimate -= values[second].mean()
                draws = draws - resampled[:, values.columns.get_loc(second)]
            low, high = np.quantile(draws, [0.025, 0.975])
            intervals.append((metric, first, second, estimate, low, high))
    return pd.DataFrame(
        intervals, columns=["metric", "model", "comparator", "estimate", "lower_95", "upper_95"]
    )


def plot_reliability(output):
    import matplotlib.pyplot as plt

    table = pd.read_csv(output / "reliability.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (name, rows) in zip(axes.flat, table.groupby("model")):
        ax.plot([0, 1], [0, 1], color="0.7", linestyle="--")
        ax.scatter(rows["mean_probability"], rows["observed_rate"],
                   s=12 + 90 * rows["rows"] / rows["rows"].max())
        ax.set_title(name.replace("_", " "))
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[table["model"].nunique():]:
        ax.set_visible(False)
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Observed fraction beating SPY")
    fig.suptitle("Holdout reliability by probability bin")
    fig.tight_layout()
    fig.savefig(output / "reliability.png", dpi=150)
    plt.close(fig)


def evaluate(output, replicates):
    frozen = {name: selected(name) for name in (*MEMBERS, "ensemble_stacked")}
    weights = frozen["ensemble_stacked"]["final_weights"]
    models = [
        logistic_l2.model(frozen["logistic_l2"]),
        random_forest.model(frozen["random_forest"]),
        gradient_boosting.model(gradient_boosting.final(frozen["gradient_boosting"])),
        mlp.model(frozen["mlp"]),
        *BASELINES,
    ]
    print("Building final feature rows", flush=True)
    train, test, fold = inputs()
    features = test.drop(columns=["label", "excess"])
    train_and_test = pd.concat([train, test], ignore_index=True)
    threshold = train["label"].mean()
    scores = {}
    probabilistic = {}
    for model in models:
        print(f"Scoring {model.name}", flush=True)
        scores[model.name] = model.fit_predict(train, features)
        probabilistic[model.name] = model.probabilistic
    scores["ensemble_mean"] = np.column_stack([scores[name] for name in MEMBERS]).mean(axis=1)
    scores["ensemble_stacked"] = weights["intercept"] + sum(
        weights[name] * scores[name] for name in MEMBERS
    )
    probabilistic.update(ensemble_mean=True, ensemble_stacked=True)

    summary, daily_tables, misses, reliability, deciles, slices = [], [], [], [], [], []
    labels = test["label"]
    calm_threshold = train.groupby("date")["vix"].first().median()
    for name, score in scores.items():
        if score.shape != (len(test),) or not np.isfinite(score).all():
            raise ValueError(f"Invalid holdout scores for {name}.")
        if probabilistic[name] and not ((0 <= score) & (score <= 1)).all():
            raise ValueError(f"Invalid holdout probabilities for {name}.")
        prediction = score >= threshold if probabilistic[name] else score > 0
        pred = test[["date", "ticker"]].assign(fold=fold.name, score=score, prediction=prediction)
        scored = pred.assign(label=labels, excess=test["excess"])
        day = daily(scored)
        daily_tables.append(day.assign(model=name))
        metrics = fold_metrics(pred, train_and_test, [fold], probabilistic[name]).iloc[0].to_dict()
        tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
        metrics.update(
            model=name, rank_correlation=day["rank_correlation"].mean(),
            top_decile_gain=day["top_decile_gain"].mean(),
            tn=tn, fp=fp, fn=fn, tp=tp,
            precision=precision_score(labels, prediction, zero_division=0),
            recall=recall_score(labels, prediction, zero_division=0),
            f1=f1_score(labels, prediction, zero_division=0),
        )
        summary.append(metrics)
        groups = {
            **{str(year): test["date"].dt.year == year for year in test["date"].dt.year.unique()},
            "top_500": test["log_dollar_volume_rank"] > 0,
            "rest": test["log_dollar_volume_rank"] <= 0,
            "calm": test["vix"] <= calm_threshold,
            "volatile": test["vix"] > calm_threshold,
        }
        for label, mask in groups.items():
            if not mask.any():
                continue
            values = fold_metrics(pred[mask], train_and_test, [fold], probabilistic[name])
            slice_daily = daily(scored[mask])
            slices.append(values.assign(
                model=name, slice=label, rank_correlation=slice_daily["rank_correlation"].mean(),
                top_decile_gain=slice_daily["top_decile_gain"].mean(),
            ))
        percentile = scored.groupby("date")["score"].rank(method="average", pct=True)
        deciles.append(scored.assign(decile=np.ceil(10 * percentile).astype(int))
                       .groupby("decile")["label"].agg(["size", "mean"]).reset_index()
                       .assign(model=name))
        if probabilistic[name]:
            for direction, mask, largest in (
                ("false_positive", prediction & (labels == 0), True),
                ("false_negative", ~prediction & (labels == 1), False),
            ):
                wrong = scored[mask].sort_values(
                    ["score", "date", "ticker"], ascending=[not largest, True, True]
                )
                misses.append(wrong.head(20).assign(model=name, direction=direction))
            bins = pd.cut(scored["score"], np.linspace(0, 1, 11), include_lowest=True)
            reliability.append(
                scored.groupby(bins, observed=True).agg(
                    rows=("label", "size"), mean_probability=("score", "mean"),
                    observed_rate=("label", "mean"),
                ).rename_axis("probability_bin").reset_index().assign(model=name)
            )
    days = pd.concat(daily_tables, ignore_index=True)
    report = pd.DataFrame(summary).sort_values("rank_correlation", ascending=False)
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "metrics.csv", index=False)
    days.to_csv(output / "daily.csv", index=False)
    bootstrap(days, fold.scored, replicates).to_csv(output / "paired_intervals.csv", index=False)
    for filename, frames in (
        ("confident_misses", misses), ("reliability", reliability),
        ("slices", slices), ("score_deciles", deciles),
    ):
        pd.concat(frames, ignore_index=True).to_csv(output / f"{filename}.csv", index=False)
    (output / "settings.json").write_text(json.dumps({
        "frozen": frozen, "threshold": threshold, "calm_vix_threshold": calm_threshold,
        "bootstrap_block": BLOCK, "bootstrap_replicates": replicates, "bootstrap_seed": 42,
    }, indent=2))
    plot_reliability(output)
    print(report[["model", "rank_correlation", "auc", "log_loss_gain", "mcc", "top_decile_gain"]]
          .to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_DIR / "tests" / "holdout")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")
    evaluate(args.output, args.bootstrap)


if __name__ == "__main__":
    main()
