from stockpred.evaluation.walk_forward import load, save
from stockpred.models.baselines import BASELINES


def main() -> None:
    data = load()
    for model in BASELINES:
        save(model, data, {})


if __name__ == "__main__":
    main()
