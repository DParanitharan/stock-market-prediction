import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, matthews_corrcoef, roc_auc_score

from stockpred.data import development
from stockpred.data.splits import make_folds


def fold_metrics(
    predictions: pd.DataFrame,
    table: pd.DataFrame,
    probabilistic: bool,
) -> pd.DataFrame:
    # Evaluate predictions on each fold using training-only base rates.

    sessions = pd.DatetimeIndex(
        pd.read_parquet(
            development.interim("nyse_calendar", "sessions"),
            columns=["session"],
        )["session"]
    )
    folds = {fold.name: fold for fold in make_folds(sessions)}

    joined = predictions.merge(
        table[["date", "ticker", "label", "excess"]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    results: list[dict[str, str | int | float]] = []

    for name, scored in joined.groupby("fold", sort=False):
        fold = folds[str(name)]
        train = table.loc[table["date"].isin(fold.train)]
        base_rate = float(train["label"].mean())

        y = scored["label"].to_numpy(dtype=int)
        scores = scored["score"].to_numpy(dtype=float)
        predicted = scored["prediction"].to_numpy(dtype=int)

        null_loss = float(
            log_loss(
                y,
                np.full(len(y), base_rate),
                labels=[0, 1],
            )
        )

        model_loss = float(log_loss(y, scores, labels=[0, 1])) if probabilistic else np.nan

        daily_rank = scored.groupby("date", sort=False)[["score", "excess"]].apply(
            lambda group: (
                group["score"].corr(group["excess"], method="spearman")
                if group["score"].nunique() > 1 and group["excess"].nunique() > 1
                else np.nan
            )
        )

        results.append(
            {
                "fold": str(name),
                "rows": len(scored),
                "train_base_rate": base_rate,
                "auc": (float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else np.nan),
                "log_loss": model_loss,
                "null_log_loss": null_loss,
                "log_loss_gain": (null_loss - model_loss if probabilistic else np.nan),
                "mcc": float(matthews_corrcoef(y, predicted)),
                "accuracy": float(accuracy_score(y, predicted)),
                "rank_correlation": float(daily_rank.mean()),
            }
        )

    return pd.DataFrame(results)


def summary(per_fold: pd.DataFrame) -> pd.DataFrame:
    # Calculate mean and sample SD of each numeric metric across folds.
    metrics = per_fold.select_dtypes(include="number")
    result = metrics.agg(["mean", "std"]).T
    return result.rename(columns={"std": "sd"})
