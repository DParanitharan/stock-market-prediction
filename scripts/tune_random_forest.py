"""Tune a random forest on the three development walk-forward folds."""

import json
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score

from stockpred.data.development import interim
from stockpred.data.splits import make_folds
from stockpred.features.panel import settings
from stockpred.utils.paths import DATA_DIR

MAX_DEPTHS = [6, 8, 12]
MIN_SAMPLES_LEAF_VALUES = [50, 100, 200]
TREE_COUNTS = [64, 128, 256]
MAX_FEATURES_VALUES = ["sqrt", 0.5, 1.0]
RANDOM_STATE = 42
N_JOBS = -1
OUTPUT_DIR = DATA_DIR.parent / "artifacts" / "random_forest"

features = settings()["model_features"]
table = pd.read_parquet(
    DATA_DIR / "processed" / "features" / "dev" / "features.parquet",
    columns=["date", "label", *features],
)
sessions = pd.DatetimeIndex(
    pd.read_parquet(interim("nyse_calendar", "sessions"), columns=["session"])["session"]
)

folds = make_folds(sessions)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

max_depth = MAX_DEPTHS[0]
min_samples_leaf = MIN_SAMPLES_LEAF_VALUES[0]
max_features = MAX_FEATURES_VALUES[0]
n_estimators = TREE_COUNTS[0]
evaluated = {}

for stage in ("structure", "max_features", "tree_count"):
    if stage == "structure":
        candidates = product(MAX_DEPTHS, MIN_SAMPLES_LEAF_VALUES, [max_features], [n_estimators])
        results_file = "tuning_results.csv"
    elif stage == "max_features":
        candidates = product([max_depth], [min_samples_leaf], MAX_FEATURES_VALUES, [n_estimators])
        results_file = "max_features_results.csv"
    else:
        candidates = product([max_depth], [min_samples_leaf], [max_features], TREE_COUNTS)
        results_file = "tree_count_results.csv"

    stage_scores = []
    for candidate, params in enumerate(candidates, start=1):
        depth, leaf_size, feature_count, tree_count = params
        for fold in folds:
            key = (params, fold.name)
            if key not in evaluated:
                train = table.loc[table["date"].isin(fold.train)]
                valid = table.loc[table["date"].isin(fold.scored)]
                print(f"{stage} | {fold.name} | candidate {candidate}: {params}", flush=True)
                forest = RandomForestClassifier(
                    n_estimators=tree_count,
                    max_depth=depth,
                    min_samples_leaf=leaf_size,
                    max_features=feature_count,
                    random_state=RANDOM_STATE,
                    n_jobs=N_JOBS,
                )
                forest.fit(train[features], train["label"])
                probability = forest.predict_proba(valid[features])[:, 1]
                auc = float(roc_auc_score(valid["label"], probability))
                loss = float(log_loss(valid["label"], probability))
                evaluated[key] = {
                    "fold": fold.name,
                    "n_estimators": tree_count,
                    "random_state": RANDOM_STATE,
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size,
                    "max_features": feature_count,
                    "train_rows": len(train),
                    "validation_rows": len(valid),
                    "roc_auc": auc,
                    "log_loss": loss,
                }
                print(f"  ROC-AUC {auc:.5f} | log loss {loss:.5f}", flush=True)
            stage_scores.append({"candidate": candidate, **evaluated[key]})

    scores = pd.DataFrame(stage_scores)
    scores.to_csv(OUTPUT_DIR / results_file, index=False)
    means = scores.groupby("candidate", as_index=False)[["roc_auc", "log_loss"]].mean()
    # AUC ties go to lower log loss, then to the earlier candidate.
    winner = means.sort_values(
        ["roc_auc", "log_loss", "candidate"], ascending=[False, True, True]
    ).iloc[0]
    selected = scores.loc[scores["candidate"] == winner["candidate"]].iloc[0]
    max_depth = int(selected["max_depth"])
    min_samples_leaf = int(selected["min_samples_leaf"])
    max_features = selected["max_features"]
    n_estimators = int(selected["n_estimators"])

best = {
    "params": {
        "n_estimators": n_estimators,
        "random_state": RANDOM_STATE,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
    },
    "selection_metric": "mean_validation_roc_auc",
    "mean_validation_roc_auc": float(winner["roc_auc"]),
    "mean_validation_log_loss": float(winner["log_loss"]),
    "features": features,
}
(OUTPUT_DIR / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")
print(f"Results saved to {OUTPUT_DIR}", flush=True)
