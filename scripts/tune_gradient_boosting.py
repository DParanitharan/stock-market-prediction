import pandas as pd

from stockpred.evaluation.walk_forward import load, save
from stockpred.models.gradient_boosting import GRID, model, search
from stockpred.utils.paths import REPO_DIR


def main() -> None:
    data = load()
    best, scores = search(data)
    output = REPO_DIR / "artifacts" / "gradient_boosting"
    output.mkdir(parents=True, exist_ok=True)
    scores.join(pd.DataFrame(GRID), on="candidate").to_csv(
        output / "tuning_results.csv", index=False
    )
    save(model(best), data, best)
    print(f"Selected: {best}")


if __name__ == "__main__":
    main()
