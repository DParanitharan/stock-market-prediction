
"""Tune Gradient Boosting on the three development walk-forward folds."""

import json
from itertools import product

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from stockpred.data.development import interim
from stockpred.data.splits import make_folds
from stockpred.features.panel import settings
from stockpred.utils.paths import DATA_DIR


# Hyperparameters to test
LEARNING_RATES = [0.01, 0.05, 0.1]
MAX_DEPTHS = [2, 3, 4]
MIN_SAMPLES_LEAF_VALUES = [50, 100, 200]
TREE_COUNTS = [100, 200, 300]

RANDOM_STATE = 42

OUTPUT_DIR = DATA_DIR.parent / "artifacts" / "gradient_boosting"


# Load features and processed dataset
features = settings()["model_features"]

table = pd.read_parquet(
    DATA_DIR / "processed" / "features" / "dev" / "features.parquet",
    columns=["date", "label", *features],
)

# Load trading calendar and create walk-forward folds
sessions = pd.DatetimeIndex(
    pd.read_parquet(
        interim("nyse_calendar", "sessions"),
        columns=["session"],
    )["session"]
)

folds = make_folds(sessions)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Dataset shape:", table.shape, flush=True)
print("Number of folds:", len(folds), flush=True)
print("Features:", features, flush=True)


# Starting hyperparameters
learning_rate = LEARNING_RATES[1]
max_depth = MAX_DEPTHS[1]
min_samples_leaf = MIN_SAMPLES_LEAF_VALUES[0]
n_estimators = TREE_COUNTS[0]

evaluated = {}


# Staged hyperparameter tuning
for stage in ("structure", "learning_rate", "tree_count"):

    if stage == "structure":
        candidates = list(product(
            [learning_rate],
            MAX_DEPTHS,
            MIN_SAMPLES_LEAF_VALUES,
            [n_estimators],
        ))
        results_file = "structure_results.csv"

    elif stage == "learning_rate":
        candidates = list(product(
            LEARNING_RATES,
            [max_depth],
            [min_samples_leaf],
            [n_estimators],
        ))
        results_file = "learning_rate_results.csv"

    else:
        candidates = list(product(
            [learning_rate],
            [max_depth],
            [min_samples_leaf],
            TREE_COUNTS,
        ))
        results_file = "tree_count_results.csv"

    stage_scores = []

    for candidate, params in enumerate(candidates, start=1):

        rate, depth, leaf_size, tree_count = params

        for fold in folds:

            key = (params, fold.name)

            if key not in evaluated:

                train = table.loc[
                    table["date"].isin(fold.train)
                ]

                valid = table.loc[
                    table["date"].isin(fold.scored)
                ]

                print(
                    f"{stage} | {fold.name} | "
                    f"candidate {candidate}/{len(candidates)}: {params}",
                    flush=True,
                )

                model = GradientBoostingClassifier(
                    n_estimators=tree_count,
                    learning_rate=rate,
                    max_depth=depth,
                    min_samples_leaf=leaf_size,
                    random_state=RANDOM_STATE,
                )

                # Train model
                model.fit(
                    train[features],
                    train["label"],
                )

                # Predict probabilities
                probability = model.predict_proba(
                    valid[features]
                )[:, 1]

                # Evaluate model
                auc = float(
                    roc_auc_score(
                        valid["label"],
                        probability,
                    )
                )

                loss = float(
                    log_loss(
                        valid["label"],
                        probability,
                        labels=[0, 1],
                    )
                )

                evaluated[key] = {
                    "fold": fold.name,
                    "learning_rate": rate,
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size,
                    "n_estimators": tree_count,
                    "random_state": RANDOM_STATE,
                    "train_rows": len(train),
                    "validation_rows": len(valid),
                    "roc_auc": auc,
                    "log_loss": loss,
                }

                print(
                    f"ROC-AUC: {auc:.5f} | "
                    f"Log loss: {loss:.5f}",
                    flush=True,
                )

            stage_scores.append({
                "candidate": candidate,
                **evaluated[key],
            })

    # Save results for this tuning stage
    scores = pd.DataFrame(stage_scores)

    scores.to_csv(
        OUTPUT_DIR / results_file,
        index=False,
    )

    # Average performance across the three folds
    means = scores.groupby(
        "candidate", as_index=False
    )[["roc_auc", "log_loss"]].mean()

    # Highest ROC-AUC wins; log loss breaks ties
    winner = means.sort_values(
        ["roc_auc", "log_loss", "candidate"],
        ascending=[False, True, True],
    ).iloc[0]

    selected = scores.loc[
        scores["candidate"] == winner["candidate"]
    ].iloc[0]

    # Update selected hyperparameters
    learning_rate = float(selected["learning_rate"])
    max_depth = int(selected["max_depth"])
    min_samples_leaf = int(selected["min_samples_leaf"])
    n_estimators = int(selected["n_estimators"])

    print(
        f"\nBest parameters after {stage}: "
        f"learning_rate={learning_rate}, "
        f"max_depth={max_depth}, "
        f"min_samples_leaf={min_samples_leaf}, "
        f"n_estimators={n_estimators}",
        flush=True,
    )


# Save final selected hyperparameters
best = {
    "params": {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "random_state": RANDOM_STATE,
    },
    "selection_metric": "mean_validation_roc_auc",
    "mean_validation_roc_auc": float(winner["roc_auc"]),
    "mean_validation_log_loss": float(winner["log_loss"]),
    "features": features,
}

(OUTPUT_DIR / "best_params.json").write_text(
    json.dumps(best, indent=2) + "\n"
)

print("\nHyperparameter tuning completed!", flush=True)
print("Best parameters:", best["params"], flush=True)
print("Mean ROC-AUC:", best["mean_validation_roc_auc"], flush=True)
print("Mean log loss:", best["mean_validation_log_loss"], flush=True)
print(f"Results saved to {OUTPUT_DIR}", flush=True)
