"""Tune and evaluate L2 logistic regression on development folds."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stockpred.data.development import interim
from stockpred.data.splits import make_folds
from stockpred.eda.design import auc
from stockpred.models.logistic_l2 import (
    fit_l2,
    log_loss,
    mcc,
    prepare_fold,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "logistic_l2"

# Candidate values, selected using development validation only.
ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0]

# True adds the two interactions specified in the team's README.
USE_INTERACTIONS = True


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (ROOT / "configs" / "features.yaml").open() as file:
        features = yaml.safe_load(file)["model_features"]

    feature_path = (
        ROOT / "data" / "processed" / "features" / "dev"
        / "features.parquet"
    )

    data = pd.read_parquet(feature_path)
    data["date"] = pd.to_datetime(data["date"])
    data["label"] = data["label"].astype(int)

    required = ["date", "ticker", "label", "excess", *features]
    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if data[required].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    if not data["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1.")

    if not np.isfinite(data[features].to_numpy(dtype=float)).all():
        raise ValueError("Features contain infinite values.")

    calendar = pd.DatetimeIndex(
        pd.read_parquet(
            interim("nyse_calendar", "sessions"),
            columns=["session"],
        )["session"]
    )

    folds = make_folds(calendar, include_vault=False)


    from stockpred.data.splits import vault_start

    if (data["date"] >= vault_start(calendar)).any():
        raise ValueError("Development data contains final-test dates.")

    print(f"Loaded {len(data):,} development rows.", flush=True)

    def get_fold(fold):
        train = data.loc[data["date"].isin(fold.train)].copy()
        valid = data.loc[data["date"].isin(fold.scored)].copy()

        if train.empty or valid.empty:
            raise ValueError(f"{fold.name} has an empty dataset.")

        if train["label"].nunique() != 2:
            raise ValueError(f"{fold.name} training needs both classes.")

        if valid["label"].nunique() != 2:
            raise ValueError(f"{fold.name} validation needs both classes.")

        return prepare_fold(
            train, valid, features, interactions=USE_INTERACTIONS
        )

    # First pass: select alpha using mean validation log loss.
    tuning_rows = []

    for fold in folds:
        train, valid, terms = get_fold(fold)

        print(
            f"\n{fold.name}: {len(train):,} training rows, "
            f"{len(valid):,} validation rows",
            flush=True,
        )

        for alpha in ALPHAS:
            print(f"  Fitting alpha={alpha} ...", flush=True)

            result = fit_l2(train, terms, alpha)
            probability = result.predict(valid)
            loss = log_loss(valid["label"], probability)

            tuning_rows.append({
                "fold": fold.name,
                "alpha": alpha,
                "log_loss": loss,
            })

            print(f"  Validation log loss: {loss:.6f}", flush=True)

    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(OUTPUT / "tuning_by_fold.csv", index=False)

    comparison = (
        tuning.groupby("alpha")["log_loss"]
        .mean()
        .sort_values()
        .rename("mean_validation_log_loss")
    )

    comparison.to_csv(OUTPUT / "alpha_comparison.csv")
    best_alpha = float(comparison.index[0])

    print("\nAlpha comparison:")
    print(comparison)
    print(f"\nSelected alpha: {best_alpha}", flush=True)

    # Second pass: save predictions for the selected alpha.
    metric_rows = []
    prediction_tables = []
    coefficient_tables = []

    for fold in folds:
        train, valid, terms = get_fold(fold)

        print(f"\nSaving selected model: {fold.name}", flush=True)

        result = fit_l2(train, terms, best_alpha)
        probability = result.predict(valid)

        # Team's specified threshold: training positive-label share.
        threshold = float(train["label"].mean())
        prediction = (probability >= threshold).astype(int)

        baseline_probability = np.full(len(valid), threshold)

        # Rank correlation is calculated across stocks per date.
        daily_ic = [
            group["probability"].corr(group["excess"], method="spearman")
            for _, group in valid.assign(
                probability=probability
            ).groupby("date")
        ]
        daily_ic = pd.Series(daily_ic).dropna()

        metric_rows.append({
            "fold": fold.name,
            "alpha": best_alpha,
            "threshold": threshold,
            "roc_auc": auc(probability, valid["label"]),
            "log_loss": log_loss(valid["label"], probability),
            "baseline_log_loss": log_loss(
                valid["label"], baseline_probability
            ),
            "mcc": mcc(valid["label"], prediction),
            "accuracy": float((prediction == valid["label"]).mean()),
            "mean_daily_rank_ic": daily_ic.mean(),
        })

        predictions = valid[
            ["date", "ticker", "label", "excess"]
        ].copy()
        predictions["fold"] = fold.name
        predictions["probability"] = np.asarray(probability)
        predictions["prediction"] = np.asarray(prediction)
        predictions["threshold"] = threshold
        prediction_tables.append(predictions)

        coefficient_tables.append(pd.DataFrame({
            "fold": fold.name,
            "term": result.model.exog_names,
            "coefficient": np.asarray(result.params),
        }))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT / "validation_metrics.csv", index=False)

    pd.concat(prediction_tables, ignore_index=True).to_csv(
        OUTPUT / "validation_predictions.csv",
        index=False,
    )

    pd.concat(coefficient_tables, ignore_index=True).to_csv(
        OUTPUT / "coefficients.csv",
        index=False,
    )

    print("\nDevelopment validation metrics:")
    print(metrics.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT}")
    print("Final-test data has not been evaluated.")


if __name__ == "__main__":
    main()