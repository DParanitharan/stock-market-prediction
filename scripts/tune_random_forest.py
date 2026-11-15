import json
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score

from stockpred.data.development import interim
from stockpred.data.splits import make_folds
from stockpred.features.panel import settings
from stockpred.models.random_forest import BEST_PARAMS_PATH
from stockpred.utils.paths import DATA_DIR

MAX_DEPTHS = (2, 4, 6, 8, 10)
MIN_SAMPLES_LEAF_VALUES = (500, 1_000, 2_000, 5_000, 10_000, 20_000)
FIXED_PARAMS = {
    "n_estimators": 300,
    "max_samples": 0.2,
    "max_features": "sqrt",
    "random_state": 42,
}
OUTPUT_DIR = DATA_DIR.parent / "artifacts" / "random_forest"
PREDICTION_KEYS = ["date", "ticker", "label"]

features = settings()["model_features"]
table = pd.read_parquet(
    DATA_DIR / "processed" / "features" / "dev" / "features.parquet",
    columns=[*PREDICTION_KEYS, *features],
)
sessions = pd.DatetimeIndex(
    pd.read_parquet(interim("nyse_calendar", "sessions"), columns=["session"])["session"]
)
folds = [
    (
        fold.name,
        table.loc[table["date"].isin(fold.train)],
        table.loc[table["date"].isin(fold.scored)],
    )
    for fold in make_folds(sessions)
]
scores = []
candidates = {}
predictions = {}
for candidate, (depth, leaf_size) in enumerate(
    product(MAX_DEPTHS, MIN_SAMPLES_LEAF_VALUES), start=1
):
    params = {**FIXED_PARAMS, "max_depth": depth, "min_samples_leaf": leaf_size}
    candidates[candidate] = params
    predictions[candidate] = []
    for fold, train, valid in folds:
        forest = RandomForestClassifier(**params, n_jobs=-1)
        forest.fit(train[features], train["label"])
        probability = forest.predict_proba(valid[features])[:, 1]
        loss = float(log_loss(valid["label"], probability, labels=[0, 1]))
        auc = float(roc_auc_score(valid["label"], probability))
        scores.append(
            {
                "candidate": candidate,
                "fold": fold,
                **params,
                "train_rows": len(train),
                "validation_rows": len(valid),
                "roc_auc": auc,
                "log_loss": loss,
            }
        )
        predictions[candidate].append(
            valid[PREDICTION_KEYS].assign(fold=fold, probability=probability)
        )
        print(
            f"{fold} | candidate {candidate} | log loss {loss:.5f} | AUC {auc:.5f}",
            flush=True,
        )

results = pd.DataFrame(scores)
# Choose the lowest mean fold log loss, breaking ties by grid order.
means = results.groupby("candidate", as_index=False)["log_loss"].mean()
winner = int(means.sort_values(["log_loss", "candidate"]).iloc[0]["candidate"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)
pd.concat(predictions[winner], ignore_index=True).to_parquet(
    OUTPUT_DIR / "validation_predictions.parquet", index=False
)
BEST_PARAMS_PATH.write_text(json.dumps(candidates[winner], indent=2) + "\n")
print(f"Selected candidate {winner}: {candidates[winner]}", flush=True)
