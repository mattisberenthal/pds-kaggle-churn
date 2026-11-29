# Churn prediction: `churn-prediction-26-27`

Predict which users of a music streaming service cancel their subscription in the 10 days after 2018-11-20.

## Problem

- **Data:** a clickstream event log (one row = one event of one user). There is no target column.
- **Churn:** the user visits the page `Cancellation Confirmation`.
- **Task:** for each of the 2,904 test users (none churned before the cutoff 2018-11-20), predict whether they
  churn in the 10 days after the cutoff.
- **Metric:** balanced accuracy on 0/1 predictions (`id,target`).

## Approach

1. **Labels from cutoff snapshots** (`labels.py`). Train logs end at churn, test logs end at the cutoff, so any
   feature over a user's whole history gives the label away (`span_days` alone has an AUC of 0.777). Instead we
   replay the test situation inside the training data: for a cutoff `c`, features only use events up to `c`, and the
   label is churn in `(c, c + 10 days]`. Cutoffs 2018-10-22 to 2018-11-10, about 310,000 rows.
2. **Features** (`features.py`, `history.py`): activity, page visits per day and page shares over the last 3, 7, 14
   and 21 days, recency, trend, level, platform and gender. Optional: long-run shares over the whole history.
3. **Validation** (`validation.py`): every holdout prediction comes from a model that never saw the user (5 user
   folds) and never saw anything after the holdout cutoff, plus a bootstrap 95 % interval.
4. **Model** (`models.py`): the mean of a strongly regularized LightGBM and a logistic regression. The threshold is
   the churn rate of the training rows.

## Results

Local experiments and the submission log: [`results/experiments.md`](results/experiments.md).

## Reproduce

```bash
uv sync
# put the competition files into data/ (see "Data")
uv run python -m churn.train --model ensemble                      # -> drive/submissions/<time>_ensemble_v1.csv
uv run python -m churn.train --model ensemble --features history   # with the long-run history features
```

Every run prints the holdout score and adds one line to `results/experiments.csv`.

### Data

Not versioned (`data/` is gitignored). Download and unzip the competition files into `data/`:

```bash
kaggle competitions download -c churn-prediction-26-27 -p data
cd data && unzip churn-prediction-26-27.zip
```

`data/` then contains `train.parquet`, `test.parquet` and `example_submission.csv`.

## Development

```bash
uv run ruff check .
uv run pytest
uv run python eda/eda.py --users 500   # EDA smoke test -> drive/outputs/eda/report.md
```

## Repository layout

| Path | Content |
|---|---|
| `eda/eda.py` | exploratory data analysis (report, figures, tables) |
| `src/churn/data.py` | loading and cleaning (personal data, duplicate timestamp, logged-out/guest events) |
| `src/churn/labels.py` | cutoff snapshots: population and label `(c, c + 10d]` without leakage |
| `src/churn/features.py` | features from the 21 days before a cutoff |
| `src/churn/history.py` | long-run features over the whole history before a cutoff |
| `src/churn/validation.py` | user- and time-disjoint holdout, bootstrap interval, experiment log |
| `src/churn/models.py` | logistic regression, LightGBM and their ensemble |
| `src/churn/submission.py` | building and checking the Kaggle submission |
| `src/churn/train.py` | command line: train, evaluate, write the submission |
| `tests/` | unit tests on small synthetic events, no competition data |
| `results/experiments.md` | local experiments and submission log: holdout vs. public leaderboard |
| `notes/` | decisions and method notes |
| `presentation/` | slides for the defense |
| `report/` | written report |

Not versioned: `data/` (competition files) and `drive/` (generated outputs, submissions, exploratory work).
