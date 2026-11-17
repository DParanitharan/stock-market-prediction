import json

import pandas as pd

from stockpred.data import development
from stockpred.data.snapshot import Interim, raw_origin, write_interim
from stockpred.data.splits import vault_start
from stockpred.evaluation.metrics import fold_metrics, summary
from stockpred.evaluation.walk_forward import load, score_folds
from stockpred.models.baselines import BASELINES
from stockpred.utils.paths import AUDIT_DIR, DATA_DIR, REPO_DIR


def main() -> None:
    table, folds = load()

    sessions = pd.DatetimeIndex(
        pd.read_parquet(
            development.interim("nyse_calendar", "sessions"),
            columns=["session"],
        )["session"]
    )
    vault = vault_start(sessions)

    origin = raw_origin(DATA_DIR, DATA_DIR / "processed" / "features" / "dev")

    for model in BASELINES:
        predictions = score_folds(model, table, folds)
        per_fold = fold_metrics(predictions, table, model.probabilistic)
        stats = summary(per_fold)

        interim = Interim(
            tables={"predictions": predictions},
            origin=origin,
            audit={
                "settings": {},
                "per_fold": json.loads(per_fold.to_json(orient="records")),
                "summary": json.loads(stats.to_json(orient="index")),
            },
        )

        write_interim(
            REPO_DIR / "artifacts" / "predictions" / model.name,
            interim,
            AUDIT_DIR / f"validation_{model.name}.json",
            vault,
        )


if __name__ == "__main__":
    main()
