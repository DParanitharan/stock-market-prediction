# Beating the Market Weekly? Excess-Return Classification of US Stocks

CS3244 Machine Learning (NUS, AY2026/27 Sem 1) group project, PG-06.

**Question:** given information available at the close of a trading day, can we predict which US stocks will beat the market (SPY) over the next five trading days, from the next day's open to the fifth day's close? And does that prediction survive honest, leakage-safe evaluation?

## Problem statement

For the 1,000 most-traded US stocks on each date (ranked by median dollar volume over the last 60 trading days, using only days with a price and needing at least 50 of them, among stocks at least 252 trading days past their first price), with 2010-2015 as the development period and 2016-2017 kept back as the final test, we predict at the **close of each trading day t** the probability that each stock's log return from the **open of trading day t+1 to the close of trading day t+5** will exceed the return of the market benchmark **SPY** over the same window.

- **Primary task:** binary classification. 1 means the stock beats SPY, 0 means it does not.
- **Horizon:** 5 trading days, counted on the NYSE calendar, fixed in advance.
- **Model output:** a probability p between 0 and 1 for every (ticker, date) pair, which also ranks the tickers on each date.
- **Entry and exit timing:** the signal is formed at the close, and the trade enters at the next open. This avoids trading at the same price that was used to make the decision.

### Why this framing

- Predicting the price itself: a "tomorrow = today" model already scores R² ≈ 0.99, trees can't predict outside the prices they were trained on, and errors on a $5 and a $500 stock aren't comparable. The adjusted prices also never actually traded.
- Predicting the return as a number: the signal is tiny next to the noise, and outliers dominate the error. The realised excess return is used only to evaluate: the primary metric is the daily rank correlation between p and it.
- Predicting plain up or down: that is mostly a forecast of the whole market. Subtracting SPY isolates what is specific to each stock.
- Fixed 10%-wide return bins: almost all weekly returns land in the two middle bins.
- Reinforcement learning: the course doesn't allow it as the core method.

The result is informative whether or not the model finds an edge.

## Success criteria

**Tier 1, statistical (required).** On a final test period that comes after all training data and is evaluated only once, the headline model must beat every baseline fixed in advance. The headline model is the equal-weight average of the probabilities of the four tuned models: logistic regression with the VIX interactions, random forest, gradient boosting and the MLP. The baselines are:

- always predicting the majority class (the reference for accuracy)
- always predicting the share of label 1 in the training data, an intercept-only model (the reference for log loss)
- momentum: predict 1 if the stock beat SPY over the past year, skipping the last month
- reversal: predict 1 if the stock lagged SPY over the past week
- moving average: predict 1 if the stock's price relative to SPY is above its 50-day average
- logistic regression on simple features

The primary metric is the daily rank correlation: on each date, the Spearman correlation between p and the realised excess return across the universe, averaged over dates. The headline model beats a baseline when the 95% interval of the difference in this metric lies above zero. Intervals come from a paired bootstrap that resamples blocks of 20 consecutive trading days, with the same blocks for every model (2,000 resamples, seed 42). The two constant baselines cannot rank stocks, so against them the headline model's own interval must lie above zero. The same comparisons must also come out positive, without intervals, in every slice: each year, the 500 most-traded stocks and the rest of the universe, and calm and volatile markets (VIX at or below its training median, or above).

ROC-AUC, log loss (as the gain over the intercept-only model, with a reliability diagram), MCC with its confusion matrix (precision, recall, F1) and the top-10% hit rate (the share of each day's top 10% that beat SPY, minus that day's overall share) are supporting evidence, reported with the same bootstrap. MCC turns p into a 0/1 prediction with a threshold fixed in advance: the share of label 1 in the training data. Every model is scored on exactly the same rows. The main result uses models trained on 2010-2015 and scored once on the whole test period; retraining with the same settings on data through 2016 and scoring 2017 is reported second.

**Tier 2, economic (reported honestly, not required).** A strategy fixed in advance, using the headline model's p: at the close of each week's last trading day, pick the top 10% of stocks, buy them in equal weights at the next session's open and sell them at the close of that week's last trading day. Trades never overlap, and a week with a holiday holds four sessions. Stocks tied at the 10% cut-off, here and in the hit rate, share the remaining places equally. Weekly returns average simple returns across stocks, not log returns. The strategy is compared against buying and holding SPY, and against buying and holding the same universe in equal weights. We report annualised return, Sharpe ratio (with the risk-free rate from Ken French's data), maximum drawdown, turnover (the share of picks that change from one week to the next) and the alpha left after the Fama-French five factors and momentum. Each buy and each sell costs 5 basis points of the amount traded in the main result, with 0 and 10 basis points alongside, plus the break-even cost: the cost per trade at which the strategy's average weekly return after costs equals SPY's over the same holding windows. Ken French's factors run from close to close, so each week's factor returns include the night before entry, which the strategy never holds. After the test we added, beside the fixed alpha, the alpha of the strategy's return minus each benchmark held over the same windows, where that night cancels.

## Feature design

- **Past returns** are split into non-overlapping segments (for example the last day, days 2-5, days 6-20 and days 21-250) rather than nested windows that share their recent days. Nested windows are strongly correlated with each other, which makes linear coefficients unstable. If a segment ends on a day without a price, the last price from up to 5 trading days earlier is used.
- **Stock features are ranked across stocks on each date** and scaled to [-1, 1]. Ranks are robust to extreme moves, comparable across years, and can never fall outside the range seen in training.
- **Market volatility (VIX)** enters as its level and its ratio to the 3-month VIX. Because it is the same for every stock on a date, the full logistic regression also gets two interactions fixed in advance: VIX × the days 2-5 return and VIX × stock volatility, formed after standardising inside each fold. Tree models find interactions on their own.
- All models use the same eight features, fixed in advance, so there is no automatic feature selection. The build stops if any single feature predicts the label suspiciously well on training data, which would point to a leak.

## Validation protocol

- **Walk-forward evaluation:** train on the past, test on the period that follows, then roll the window forward. The training window is expanding: each step trains on all earlier data.
- **Purge gap:** a gap of h trading days separates each training period from the test period. Labels from consecutive days overlap, so without the gap the test outcome would leak into training.
- **No random shuffling** anywhere.
- **The final test period (from 2016-01-04) stayed unseen until the final evaluation.** Before it, no analysis, EDA, plot or report used its returns or prices, and preprocessing only checked its rows for errors. Since then it is read only to explain the results (`scripts/diagnose_holdout.py`), and nothing found there changes a model, setting or rule.

## Results

The final evaluation ran with the frozen models and the rules above (commit `1bb0456`). Its results are the `holdout_*` tables in `reports/tables/`, with the audit `reports/audits/holdout.json`. The `diagnosis_*` tables and figures, made afterwards to explain them (commit `c9e817d`), change no result or rule.

- **Tier 1 was not met.** Over 465 test dates from 2016-01-04 to 2017-11-03, the headline model's daily rank correlation was 0.004 (95% interval -0.032 to 0.039). Its leads over momentum (+0.009), reversal (+0.001), the moving average (+0.014) and plain logistic regression (+0.001) all have intervals that include zero, and so does its own interval, which decides the two constant baselines. By year it was -0.027 in 2016 and +0.041 in 2017, against 0.023, 0.032 and 0.070 in the validation years 2013-2015.
- **Every trained model and both ensembles** had a ROC-AUC between 0.506 and 0.508 and a worse log loss than the intercept-only model. Applied to every model, the same rule found none that beat any baseline.
- **The 2017 retrain** reached a daily rank correlation of 0.042 (-0.007 to 0.088) and beat only the moving average.
- **Tier 2.** Before costs the strategy returned 7.5% a year, against 14.2% for the equal-weight universe and 19.7% for holding SPY, so it trailed SPY even before costs. After 5 basis points per trade it returned 2.1% (Sharpe ratio 0.25). Its alpha after the factors was -8.5% a year (t = -1.7). Against the universe held over the same windows, where the night before entry cancels, it was -2.7% (t = -0.7). In the 2017 retrain it returned 8.1% after costs, against 18.8% for SPY.
- **Why.** The headline model ranked stocks mostly by past-year momentum and low volatility: its per-date rank correlation with those inputs was +0.66 and -0.76 in the test. Both signals reversed in 2016, when the momentum factor lost 21% over the held weeks, which accounts for most of that year's loss. The ranking signal returned in 2017. The probabilities were also one to three points too low at every VIX level, because more stocks beat SPY in 2016-2017 than in training at the same VIX. Even if the headline model had kept its validation lead, each Tier 1 comparison had only an 11-63% chance of passing.
- **Feature weights.** The logistic regression's standardised coefficients for each fold are in `reports/tables/logistic_l2_coefficients.csv`.
- **Not tested:** other horizons, a rolling training window, ETFs and data after 2017, all dropped before the test. Ken French's daily risk-free rate is rounded to zero in 2013-2017, so the Sharpe ratios use zero.

## Out of scope and limitations

- No live trading, no intraday data, and no news or fundamentals.
- Reinforcement learning is not used as the core method.
- ETFs are excluded from the universe. SPY is used only as the benchmark.
- The base dataset contains only companies that survived to 2017, which is survivorship bias. Its prices are also adjusted for splits and dividends. Both are acknowledged and their effects discussed.

## Repository layout

```text
configs/        Run settings (YAML), added together with the code that reads them
data/           Git-ignored. raw/ (read-only downloads), external/, interim/, processed/
docs/           References for the report (see docs/README.md)
notebooks/      Exploration and figures only; logic lives in src/
reports/        Generated outputs: audits/, figures/, tables/
scripts/        Thin command-line entry points calling src/
src/stockpred/  The library: data, features, labels, models, evaluation, pipeline, utils
tests/          unit/ and data/ (contracts)
artifacts/      Git-ignored saved predictions, tuning results and ensemble weights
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
python scripts/tune.py random_forest  # tune the random forest on folds 1-3 (15-50 minutes)
python scripts/tune.py logistic_l2    # tune logistic regression with VIX interactions
python scripts/tune.py logistic_l2_plain  # the same without them (baseline 6)
python scripts/tune.py gradient_boosting  # tune gradient boosting on folds 1-3 (about 7 minutes)
python scripts/tune.py mlp            # tune the MLP on folds 1-3 (about 75 minutes)
python scripts/build_ensembles.py     # average and stack the four tuned models (seconds)
python scripts/evaluate_holdout.py    # the one-time final test on 2016-2017 (about 8 minutes)
python scripts/diagnose_holdout.py    # explain the final test afterwards (under a minute)
pytest                                # run the tests
```
