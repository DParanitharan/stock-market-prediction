"""Tune histogram Gradient Boosting using walk-forward validation."""

import json

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from stockpred.data.development import interim
from stockpred.data.splits import make_folds
from stockpred.features.panel import settings
from stockpred.models.gradient_boosting_config import BEST_PARAMS
from stockpred.utils.paths import DATA_DIR

LEARNING_RATES = [0.01, 0.02, 0.05]
TREE_COUNTS = range(10, 601, 10)

OUTPUT_DIR = DATA_DIR.parent / "artifacts" / "gradient_boosting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

features = settings()["model_features"]

table = pd.read_parquet(
    DATA_DIR / "processed" / "features" / "dev" / "features.parquet",
    columns=["date", "label", *features],
)

sessions = pd.DatetimeIndex(
    pd.read_parquet(
        interim("nyse_calendar", "sessions"),
        columns=["session"],
    )["session"]
)

folds = make_folds(sessions)

print("Dataset shape:", table.shape, flush=True)
print("Number of folds:", len(folds), flush=True)

results = []
predictions = []

for learning_rate in LEARNING_RATES:
    for fold in folds:
        train = table.loc[table["date"].isin(fold.train)]
        valid = table.loc[table["date"].isin(fold.scored)]

        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=10,
            max_depth=BEST_PARAMS["max_depth"],
            min_samples_leaf=BEST_PARAMS["min_samples_leaf"],
            early_stopping=False,
            random_state=BEST_PARAMS["random_state"],
            warm_start=True,
        )

        for tree_count in TREE_COUNTS:
            model.set_params(max_iter=tree_count)
            model.fit(train[features], train["label"])

            probability = model.predict_proba(valid[features])[:, 1]

            loss = float(log_loss(valid["label"], probability, labels=[0, 1]))
            auc = float(roc_auc_score(valid["label"], probability))

            results.append(
                {
                    "fold": fold.name,
                    "learning_rate": learning_rate,
                    "max_iter": tree_count,
                    "log_loss": loss,
                    "roc_auc": auc,
                }
            )

            predictions.append(
                pd.DataFrame(
                    {
                        "date": valid["date"].to_numpy(),
                        "fold": fold.name,
                        "learning_rate": learning_rate,
                        "max_iter": tree_count,
                        "label": valid["label"].to_numpy(),
                        "probability": probability,
                    }
                )
            )

            print(
                f"{fold.name} | lr={learning_rate} | "
                f"trees={tree_count} | "
                f"log loss={loss:.5f} | AUC={auc:.5f}",
                flush=True,
            )

# Save tuning results
scores = pd.DataFrame(results)
scores.to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)

# Select by lowest mean validation log loss
means = scores.groupby(["learning_rate", "max_iter"], as_index=False)[
    ["log_loss", "roc_auc"]
].mean()

winner = means.sort_values(
    ["log_loss", "max_iter", "learning_rate"],
    ascending=[True, True, True],
).iloc[0]

best_params = {
    "learning_rate": float(winner["learning_rate"]),
    "max_iter": int(winner["max_iter"]),
    "max_depth": BEST_PARAMS["max_depth"],
    "min_samples_leaf": BEST_PARAMS["min_samples_leaf"],
    "early_stopping": False,
    "random_state": BEST_PARAMS["random_state"],
}

# Save validation predictions for selected settings
selected_predictions = [
    frame
    for frame in predictions
    if frame["learning_rate"].iloc[0] == best_params["learning_rate"]
    and frame["max_iter"].iloc[0] == best_params["max_iter"]
]

pd.concat(selected_predictions, ignore_index=True).to_parquet(
    OUTPUT_DIR / "validation_predictions.parquet",
    index=False,
)

summary = {
    "params": best_params,
    "selection_metric": "mean_validation_log_loss",
    "mean_validation_log_loss": float(winner["log_loss"]),
    "mean_validation_roc_auc": float(winner["roc_auc"]),
    "features": features,
}

(OUTPUT_DIR / "best_params.json").write_text(json.dumps(summary, indent=2) + "\n")

print("\nTuning completed!", flush=True)
print("Best parameters:", best_params, flush=True)
print("Mean log loss:", summary["mean_validation_log_loss"], flush=True)
print("Mean ROC-AUC:", summary["mean_validation_roc_auc"], flush=True)
