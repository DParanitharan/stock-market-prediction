import pandas as pd

from stockpred.evaluation.walk_forward import load, save, tune
from stockpred.models.random_forest import GRID, model
from stockpred.utils.paths import REPO_DIR


def main() -> None:
    data = load()
    best, scores = tune(model, GRID, data)
    output = REPO_DIR / "artifacts" / "random_forest"
    output.mkdir(parents=True, exist_ok=True)
    scores.join(pd.DataFrame(GRID), on="candidate").to_csv(
        output / "tuning_results.csv", index=False
    )
    save(model(best), data, best)
    print(f"Selected: {best}")


if __name__ == "__main__":
    main()
