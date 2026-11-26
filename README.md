# BTC 10-Second Order Book Prediction

Predict whether the BTCUSDT mid-price moves down, up, or stays flat ten seconds later using Binance Futures top-five order-book snapshots. This is a machine-learning evaluation project; it does not establish a profitable trading strategy.

## Data and method

Four isolated trading days are used: August 1, September 1, October 1, and November 1, 2026. The original preprocessing matches each one-second UTC grid timestamp to the latest preceding snapshot, without a snapshot-age tolerance. It builds eleven features covering spread, top-five depth, imbalance, microprice deviation, and backward-looking price and imbalance changes. The target compares mid-price with its value ten seconds later: down = 0, up = 1, flat = 2.

Models are a training-derived majority-class baseline, StandardScaler plus LogisticRegression(max_iter=1000), and XGBoost with 100 estimators, max_depth=3, learning_rate=0.05 and random_state=42. Scaling is fitted on training data only. October and November use five expanding walk-forward folds with a ten-row gap. The cross-day experiment trains on August, September and October and evaluates on November. Macro F1 and class diagnostics use explicit labels; undefined precision/recall/F1 values are set to zero.

## Verified results

The notebook computes this comparison directly from its evaluation functions. Values below were reproduced using the dependencies listed in requirements.txt.

| Evaluation | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| October walk-forward | Majority baseline | 0.393471 | 0.186952 |
| October walk-forward | Logistic Regression | 0.494284 | 0.366660 |
| October walk-forward | XGBoost | 0.490088 | 0.400153 |
| November walk-forward | Majority baseline | 0.630131 | 0.257112 |
| November walk-forward | Logistic Regression | 0.649552 | 0.367522 |
| November walk-forward | XGBoost | 0.675849 | 0.509374 |
| August–October → November | Majority baseline | 0.631857 | 0.258134 |
| August–October → November | Logistic Regression | 0.547618 | 0.501949 |
| August–October → November | XGBoost | 0.663286 | 0.549849 |

Walk-forward scores are means of per-fold metrics, which can differ from metrics computed on pooled out-of-fold predictions. Results may vary with platform and dependency versions.

## Run locally

Verified with Python 3.13.7. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Open `btc_10_forecast_cleaned.ipynb` in a notebook editor, select this environment as the Python kernel, and run all cells from the project root. For a browser interface, install JupyterLab separately with `python -m pip install jupyterlab`, then run `jupyter lab`.

### Dataset source

The original data provider is [Tardis.dev](https://tardis.dev/), using Binance USDT Futures (`binance-futures`) BTCUSDT top-five order-book snapshots (`book_snapshot_5`). See the [downloadable CSV documentation](https://docs.tardis.dev/downloadable-csv-files) and [Binance Futures data coverage](https://docs.tardis.dev/historical-data-details/binance-futures). The provider documents free access to historical datasets for the first day of each month.

| Trading date (UTC) | Download |
|---|---|
| 2026-08-01 | [BTCUSDT.csv.gz](https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2026/08/01/BTCUSDT.csv.gz) |
| 2026-09-01 | [BTCUSDT.csv.gz](https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2026/09/01/BTCUSDT.csv.gz) |
| 2026-10-01 | [BTCUSDT.csv.gz](https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2026/10/01/BTCUSDT.csv.gz) |
| 2026-11-01 | [BTCUSDT.csv.gz](https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2026/11/01/BTCUSDT.csv.gz) |

Raw datasets are intentionally excluded. Create `data_btc/` in the project root, download the files individually and rename each compressed CSV to its corresponding local filename (the notebook expects these exact names):

```text
BTCUSDT_book_snapshot_5_2026-08-01.csv.gz
BTCUSDT_book_snapshot_5_2026-09-01.csv.gz
BTCUSDT_book_snapshot_5_2026-10-01.csv.gz
BTCUSDT_book_snapshot_5_2026-11-01.csv.gz
```

Each compressed CSV needs a Unix `timestamp` in microseconds and `asks[i].price`, `asks[i].amount`, `bids[i].price`, and `bids[i].amount` columns for levels i=0 through 4. No data downloader or access credentials are included. The nine tests use synthetic data and run without the raw datasets.

## Project structure

- `src/config.py`: features, labels, and XGBoost configuration.
- `src/preprocessing.py`: resampling and feature engineering.
- `src/targets.py`: future price and direction labels.
- `src/models.py`: independent model factories.
- `tests_btc/test_project.py`: nine tests for labels, target horizon, features, model factories, and backward matching.
- `btc_10_forecast_cleaned.ipynb`: experiments, diagnostics, results, and discussion.

## Limitations

- Only four isolated trading days are used.
- Class distributions vary substantially across days.
- Directional movements are frequently classified as flat.
- November was inspected repeatedly during development; it is not an untouched final test set.
- Backward matching can carry stale snapshots forward.
- Only five book levels are used; trade flow is excluded.
- Extensive hyperparameter tuning, class weighting, and feature ablation were not conducted.
- Feature importance does not establish causality.
- Long-term data, label, and concept drift were not evaluated.
- Predictions describe direction, not movement magnitude.
- No trading backtest or live evaluation includes fees, spread, slippage, latency, or market impact.

Outperforming a majority baseline does not establish profitability or production readiness.
