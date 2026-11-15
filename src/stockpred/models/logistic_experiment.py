"""Shared development experiment for logistic L2 and baseline 6."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stockpred.data.development import interim
from stockpred.data.splits import Fold, make_folds, vault_start
from stockpred.eda.design import auc
from stockpred.models.logistic_l2 import (
    fit_l2,
    log_loss,
    mcc,
    prepare_fold,
)

ALPHAS = (
    0.0001,
    0.001,
    0.01,
    0.03,
    0.05,
    0.1,
    0.2,
    0.3,
    1.0,
)


@dataclass
class Candidate:
    """Retain predictions and coefficients without keeping the model."""

    probability: pd.Series
    coefficients: pd.DataFrame


def select_alpha(
    tuning: pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    """Select by mean log loss, using smaller alpha for exact ties."""
    comparison = (
        tuning.groupby("alpha", as_index=False)
        .agg(mean_validation_log_loss=("log_loss", "mean"))
        .sort_values(["mean_validation_log_loss", "alpha"])
    )

    best_alpha = float(comparison.iloc[0]["alpha"])
    return best_alpha, comparison


def evaluate(
    data: pd.DataFrame,
    folds: list[Fold],
    features: list[str],
    output: Path,
    *,
    interactions: bool,
    alphas: tuple[float, ...] = ALPHAS,
) -> pd.DataFrame:
    """Fit each candidate once per fold and reuse its predictions."""
    if not alphas or len(set(alphas)) != len(alphas) or any(alpha <= 0 for alpha in alphas):
        raise ValueError("Provide distinct, positive alphas.")

    output.mkdir(parents=True, exist_ok=True)

    model_name = "with_interactions" if interactions else "without_interactions"

    tuning_rows: list[dict[str, str | float]] = []
    cache: dict[tuple[str, float], Candidate] = {}
    validation: dict[str, pd.DataFrame] = {}
    thresholds: dict[str, float] = {}

    for fold in folds:
        train = data.loc[data["date"].isin(fold.train)].copy()
        valid = data.loc[data["date"].isin(fold.scored)].copy()

        if train.empty or valid.empty:
            raise ValueError(f"{fold.name}: empty training or validation rows.")

        if train["label"].nunique() != 2 or valid["label"].nunique() != 2:
            raise ValueError(f"{fold.name}: both classes are required.")

        thresholds[fold.name] = float(train["label"].mean())

        validation[fold.name] = valid[["date", "ticker", "label", "excess"]].copy()

        train, valid, terms = prepare_fold(
            train,
            valid,
            features,
            interactions=interactions,
        )

        print(
            f"\n{model_name}, {fold.name}: train={len(train):,}, valid={len(valid):,}",
            flush=True,
        )

        for alpha in alphas:
            print(f"  Fitting alpha={alpha} ...", flush=True)

            result = fit_l2(train, terms, alpha)

            probability = pd.Series(
                np.asarray(result.predict(valid), dtype=float),
                index=valid.index,
            )

            loss = log_loss(valid["label"], probability)

            tuning_rows.append(
                {
                    "model": model_name,
                    "fold": fold.name,
                    "alpha": alpha,
                    "log_loss": loss,
                    "roc_auc": auc(probability, valid["label"]),
                    "training_rows": float(len(train)),
                    "validation_rows": float(len(valid)),
                }
            )

            cache[(fold.name, alpha)] = Candidate(
                probability=probability,
                coefficients=pd.DataFrame(
                    {
                        "model": model_name,
                        "fold": fold.name,
                        "alpha": alpha,
                        "term": result.model.exog_names,
                        "coefficient": np.asarray(result.params),
                    }
                ),
            )

            print(f"  Log loss: {loss:.6f}", flush=True)

    tuning = pd.DataFrame(tuning_rows)
    best_alpha, comparison = select_alpha(tuning)

    tuning.to_csv(output / "tuning_by_fold.csv", index=False)
    comparison.to_csv(output / "alpha_comparison.csv", index=False)

    metric_rows: list[dict[str, str | float]] = []
    prediction_tables: list[pd.DataFrame] = []
    coefficient_tables: list[pd.DataFrame] = []

    # Reuse saved predictions. There is no model fitting below.
    for fold in folds:
        selected = cache[(fold.name, best_alpha)]
        rows = validation[fold.name].copy()

        probability = selected.probability
        threshold = thresholds[fold.name]
        prediction = (probability >= threshold).astype(int)
        baseline = pd.Series(threshold, index=rows.index)

        rows["probability"] = probability
        rows["prediction"] = prediction
        rows["threshold"] = threshold
        rows["fold"] = fold.name
        rows["model"] = model_name
        rows["alpha"] = best_alpha

        daily_ic = pd.Series(
            [
                group["probability"].corr(
                    group["excess"],
                    method="spearman",
                )
                for _, group in rows.groupby("date")
            ]
        ).dropna()

        metric_rows.append(
            {
                "model": model_name,
                "fold": fold.name,
                "alpha": best_alpha,
                "threshold": threshold,
                "roc_auc": auc(probability, rows["label"]),
                "log_loss": log_loss(rows["label"], probability),
                "baseline_log_loss": log_loss(rows["label"], baseline),
                "mcc": mcc(rows["label"], prediction),
                "accuracy": float((prediction == rows["label"]).mean()),
                "mean_daily_rank_ic": float(daily_ic.mean()),
            }
        )

        prediction_tables.append(rows)
        coefficient_tables.append(selected.coefficients)

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        output / "validation_metrics.csv",
        index=False,
    )

    pd.concat(prediction_tables, ignore_index=True).to_csv(
        output / "validation_predictions.csv",
        index=False,
    )

    pd.concat(coefficient_tables, ignore_index=True).to_csv(
        output / "coefficients.csv",
        index=False,
    )

    settings = {
        "model": model_name,
        "interactions": interactions,
        "features": features,
        "alpha_grid": list(alphas),
        "selected_alpha": best_alpha,
        "selection_metric": "mean_validation_log_loss",
        "threshold_rule": "training_positive_label_share",
        "final_test_evaluated": False,
    }

    (output / "best_params.json").write_text(json.dumps(settings, indent=2) + "\n")

    print(f"\nSelected alpha: {best_alpha}")
    print(metrics.to_string(index=False))
    print(f"\nResults: {output}")
    print("Final-test data has not been evaluated.")

    return metrics


def compare_saved(root: Path) -> None:
    """Write comparison tables after both specifications finish."""
    parent = root / "artifacts" / "logistic_l2"

    files = [
        parent / specification / "validation_metrics.csv"
        for specification in (
            "with_interactions",
            "without_interactions",
        )
    ]

    if not all(path.exists() for path in files):
        return

    combined = pd.concat(
        [pd.read_csv(path) for path in files],
        ignore_index=True,
    )

    combined.to_csv(
        parent / "comparison_by_fold.csv",
        index=False,
    )

    metric_columns = [
        "roc_auc",
        "log_loss",
        "baseline_log_loss",
        "mcc",
        "accuracy",
        "mean_daily_rank_ic",
    ]

    summary = combined.groupby("model", as_index=False)[metric_columns].mean()

    summary.to_csv(
        parent / "comparison_mean.csv",
        index=False,
    )

    print("\nComparison:")
    print(summary.to_string(index=False))


def run(*, interactions: bool) -> None:
    """Load development inputs and run one model specification."""
    root = Path(__file__).resolve().parents[3]

    config = yaml.safe_load((root / "configs" / "features.yaml").read_text())
    features = [str(name) for name in config["model_features"]]

    data = pd.read_parquet(root / "data/processed/features/dev/features.parquet")
    data["date"] = pd.to_datetime(data["date"])

    calendar = pd.DatetimeIndex(
        pd.read_parquet(
            interim("nyse_calendar", "sessions"),
            columns=["session"],
        )["session"]
    )

    if (data["date"] >= vault_start(calendar)).any():
        raise ValueError("Development input includes final-test dates.")

    specification = "with_interactions" if interactions else "without_interactions"

    output = root / "artifacts" / "logistic_l2" / specification

    print(
        f"Loaded {len(data):,} development rows.",
        flush=True,
    )

    evaluate(
        data,
        make_folds(calendar),
        features,
        output,
        interactions=interactions,
    )

    (output / "input_config.yaml").write_text((root / "configs/data.yaml").read_text())

    compare_saved(root)
