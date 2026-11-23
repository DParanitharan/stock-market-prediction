"""Average and stack the four tuned models' saved validation predictions.

Usage: python scripts/build_ensembles.py
"""

from stockpred.evaluation.walk_forward import load, save
from stockpred.models.ensemble import (
    MEMBERS,
    fold_weights,
    mean_ensemble,
    member_scores,
    stacked_ensemble,
)
from stockpred.utils.paths import ARTIFACT_DIR


def main() -> None:
    data = load()
    scores = member_scores(data)
    save(mean_ensemble(scores), data, {"members": MEMBERS, "rule": "mean probability"})

    weights = fold_weights(scores, data)
    output = ARTIFACT_DIR / "ensemble_stacked"
    output.mkdir(parents=True, exist_ok=True)
    weights.to_csv(output / "weights.csv", index=False)
    settings = {
        "members": MEMBERS,
        "rule": "non-negative least squares on probabilities, earlier validation years",
        "final_weights": weights.set_index("fit").loc["final"].to_dict(),
    }
    # Stacking learns from earlier validation years, so the first fold has no score.
    save(stacked_ensemble(scores), data._replace(folds=data.folds[1:]), settings)
    print(weights.to_string(index=False))


if __name__ == "__main__":
    main()
