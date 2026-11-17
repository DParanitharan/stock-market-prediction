# Beating the Market Weekly? Excess-Return Classification of US Stocks

CS3244 Machine Learning (NUS, AY2026/27 Sem 1) group project, PG-06.

**Question:** given information available at the close of a trading day, can we predict which US stocks will beat the market (SPY) over the next five trading days, from Monday's open to Friday's close? And does that prediction survive honest, leakage-safe evaluation?

## Problem statement

For the 1,000 most-traded US stocks on each date (ranked by median dollar volume over the last 60 trading days, using only days with a price and needing at least 50 of them, among stocks at least 252 trading days past their first price), with 2010-2015 as the development period and 2016-2017 kept back as the final test, we predict at the **close of each trading day t** the probability that each stock's log return from the **open of trading day t+1 to the close of trading day t+5** will exceed the return of the market benchmark **SPY** over the same window.

- **Primary task:** binary classification. 1 means the stock beats SPY, 0 means it does not.
- **Horizon:** 5 trading days, counted on the NYSE calendar, fixed in advance.
- **Model output:** a probability p between 0 and 1 for every (ticker, date) pair, which also ranks the tickers on each date.
- **Entry and exit timing:** the signal is formed at the close, and the trade enters at the next open. This avoids trading at the same price that was used to make the decision.

### Why this framing

- Predicting the price itself: a "tomorrow = today" model already scores R² ≈ 0.99, trees can't predict outside the prices they were trained on, and errors on a $5 and a $500 stock aren't comparable. The adjusted prices also never actually traded.
- Predicting the return as a number: the signal is tiny next to the noise, and outliers dominate the error. We keep it as a secondary metric (rank correlation between p and the realised excess return).
- Predicting plain up or down: that is mostly a forecast of the whole market. Subtracting SPY isolates what is specific to each stock.
- Fixed 10%-wide return bins: almost all weekly returns land in the two middle bins.
- Reinforcement learning: the course doesn't allow it as the core method.

The result is informative whether or not the model finds an edge.

## Success criteria

**Tier 1, statistical (required).** On a final test period that comes after all training data and is evaluated only once, the model must beat every baseline fixed in advance:

- always predicting the majority class (the reference for accuracy)
- always predicting the share of label 1 in the training data, an intercept-only model (the reference for log loss)
- momentum: predict 1 if the stock beat SPY over the past year, skipping the last month
- reversal: predict 1 if the stock lagged SPY over the past week
- moving average: predict 1 if the stock's price relative to SPY is above its 50-day average
- logistic regression on simple features

Performance is measured by ROC-AUC, log loss, MCC and the rank correlation between p and the realised excess return. MCC turns p into a 0/1 prediction with a threshold fixed in advance: the share of label 1 in the training data. Every model is scored on exactly the same rows. Each metric gets a 95% confidence interval from a bootstrap that resamples whole dates, and models are compared with a paired test. Results must hold across slices: individual years, the 500 most-traded stocks vs the rest of the universe, and calm vs volatile markets.

**Tier 2, economic (reported honestly, not required).** A strategy fixed in advance: each Friday, buy the top 10% of stocks by p in equal weights, enter at Monday's open, exit at Friday's close, with no overlapping trades. It is compared against buying and holding SPY, and against buying and holding the same universe in equal weights. We report annualised return, Sharpe ratio, maximum drawdown and turnover, both before and after transaction costs.

## Feature design

- **Past returns** are split into non-overlapping segments (for example the last day, days 2-5, days 6-20 and days 21-250) rather than nested windows that share their recent days. Nested windows are strongly correlated with each other, which makes linear coefficients unstable. If a segment ends on a day without a price, the last price from up to 5 trading days earlier is used.
- **Stock features are ranked across stocks on each date** and scaled to [-1, 1]. Ranks are robust to extreme moves, comparable across years, and can never fall outside the range seen in training.
- **Market volatility (VIX)** enters as its level and its ratio to the 3-month VIX. Because it is the same for every stock on a date, the full logistic regression also gets two interactions fixed in advance: VIX × the days 2-5 return and VIX × stock volatility, formed after standardising inside each fold. Tree models find interactions on their own.
- All models use the same eight features, fixed in advance, so there is no automatic feature selection. The build stops if any single feature predicts the label suspiciously well on training data, which would point to a leak.

## Validation protocol

- **Walk-forward evaluation:** train on the past, test on the period that follows, then roll the window forward. The training window is expanding: each step trains on all earlier data.
- **Purge gap:** a gap of h trading days separates each training period from the test period. Labels from consecutive days overlap, so without the gap the test outcome would leak into training.
- **No random shuffling** anywhere.
- **The final test period (from 2016-01-04) stays unseen until the final evaluation.** No analysis, EDA, plot or report uses its returns or prices. Preprocessing only checks its rows for errors.

## Out of scope and limitations

- No live trading, no intraday data, and no news or fundamentals.
- Reinforcement learning is not used as the core method.
- ETFs are excluded from the universe. SPY is used only as the benchmark.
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
python scripts/build_interim.py       # typed, validated Parquet tables in data/interim/
python scripts/build_features.py      # the model table in data/processed/, development years only
python scripts/score_baselines.py     # score 5 baselines on development folds 1-3
python scripts/tune_random_forest.py  # tune the random forest on folds 1-3 (15-50 minutes)
python scripts/train_logistic_l2.py   # tune logistic regression with VIX interactions; _baseline.py without
python scripts/tune_gradient_boosting.py  # tune gradient boosting on folds 1-3 (about 7 minutes)
python scripts/tune_mlp.py            # tune the MLP on folds 1-3 (about 75 minutes)
python scripts/build_ensembles.py     # average and stack the four tuned models (seconds)
pytest                                # run the tests
```
