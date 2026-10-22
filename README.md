# Beating the Market Weekly? Excess-Return Classification of US Stocks

CS3244 Machine Learning (NUS, AY2026/27 Sem 1) group project, PG-06.

**Question:** given information available at the close of a trading day, can we predict which US stocks will beat the market (SPY) over the next five trading days, from Monday's open to Friday's close? And does that prediction survive honest, leakage-safe evaluation?

## Problem statement

For a liquid universe of US stocks, with 2010-2017 as the development period, we predict at the **close of each trading day t** the probability that each stock's log return from the **open of trading day t+1 to the close of trading day t+5** will exceed the return of the market benchmark **SPY** over the same window.

- **Primary task:** binary classification. 1 means the stock beats SPY, 0 means it does not.
- **Extension:** five classes, the quintiles of excess return across stocks on each date.
- **Horizon:** 5 trading days, counted on the NYSE calendar. A 1-day and a 20-day horizon are fixed in advance as comparisons. The horizon is never chosen from test results.
- **Model output:** a probability p between 0 and 1 for every (ticker, date) pair, which also ranks the tickers on each date.
- **Entry and exit timing:** the signal is formed at the close, and the trade enters at the next open. This avoids trading at the same price that was used to make the decision.

### Why this framing

| Alternative | Why we did not choose it |
|---|---|
| Predicting the price itself | Prices drift without a stable level. A "tomorrow = today" model already scores R² ≈ 0.99, so price error mostly rewards copying yesterday. Tree models cannot predict outside the price range they were trained on. Errors on a $5 stock and a $500 stock are not comparable. The dataset's adjusted prices never actually traded at those levels. |
| Predicting the return as a number | The signal is very weak compared to the noise, and large outlier returns dominate the error. We keep it as a secondary metric: the rank correlation between p and the realised excess return. |
| Predicting plain up or down | This is mostly a forecast of the whole market. Subtracting SPY's move isolates the part that is specific to each stock. |
| Fixed 10%-wide return bins | Almost all weekly returns fall in the two middle bins. Quintiles, which put equal numbers of stocks in each class, replace this as the extension. |
| Reinforcement learning | Not allowed as the core method by the course. |

The result is informative whether or not the model finds an edge.

## Success criteria

**Tier 1, statistical (required).** On a final test period that comes after all training data and is evaluated only once, the model must beat every baseline fixed in advance:

- always predicting the majority class
- momentum: the sign of the stock's past h-day excess return
- a moving-average rule
- logistic regression on simple features

Performance is measured by ROC-AUC, log loss, MCC and the rank correlation between p and the realised excess return. Each metric gets a 95% confidence interval from a bootstrap that resamples whole dates, and models are compared with a paired test. Results must hold across slices: individual years, stocks vs ETFs, and calm vs volatile markets.

**Tier 2, economic (reported honestly, not required).** A strategy fixed in advance: each Friday, buy the top 10% of stocks by p in equal weights, enter at Monday's open, exit at Friday's close, with no overlapping trades. It is compared against buying and holding SPY, and against buying and holding the same universe in equal weights. We report annualised return, Sharpe ratio, maximum drawdown and turnover, both before and after transaction costs.

## Validation protocol

- **Walk-forward evaluation:** train on the past, test on the period that follows, then roll the window forward. The training window is either rolling or expanding.
- **Purge gap:** a gap of h trading days separates each training period from the test period. Labels from consecutive days overlap, so without the gap the test outcome would leak into training.
- **No random shuffling** anywhere.

## Out of scope and limitations

- No live trading, no intraday data, and no news or fundamentals.
- Reinforcement learning is not used as the core method.
- The base dataset contains only companies that survived to 2017, which is survivorship bias. Its prices are also adjusted for splits and dividends. Both are acknowledged and their effects discussed.

## Repository layout

```
configs/        Run settings (YAML), added together with the code that reads them
data/           Git-ignored. raw/ (read-only downloads), external/, interim/, processed/
docs/           References for the report (see docs/README.md)
notebooks/      Exploration and figures only; logic lives in src/
reports/        Generated outputs: audits/, figures/, tables/
scripts/        Thin command-line entry points calling src/
src/stockpred/  The library: data, features, labels, models, evaluation, pipeline, utils
tests/          unit/, property/, data/ (contracts), integration/, fixtures/
artifacts/      Git-ignored trained models and experiment-tracking files
```

## Setup

Requires [Miniconda](https://docs.conda.io/en/latest/miniconda.html). From the repository root:

```bash
conda env create -f environment.yml   # once: creates the "stockpred" environment
conda activate stockpred              # every new terminal
python scripts/download_data.py       # all sources; or name some: kaggle cboe french calendar
pytest                                # run the tests
```
