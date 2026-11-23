"""Explain the final test after it ran: diagnosis tables and figures in reports/."""

from stockpred.evaluation.diagnosis import run


def main() -> None:
    loadings = run()["factor_loadings"]
    print(loadings[["alpha_annual", "alpha_t"]].to_string())


if __name__ == "__main__":
    main()
