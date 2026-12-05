# Churn prediction: `churn-prediction-26-27`

Predict which users of a music streaming service cancel their subscription in the 10 days after 2018-11-20.

## Problem

- **Data:** a clickstream event log (one row = one event of one user). There is no target column.
- **Churn:** the user visits the page `Cancellation Confirmation`.
- **Task:** for each of the 2,904 test users (none churned before the cutoff 2018-11-20), predict whether they
  churn in the 10 days after the cutoff.
- **Metric:** balanced accuracy on 0/1 predictions (`id,target`).

## Approach

1. **Labels from cutoff snapshots.** Train logs end at churn, test logs end at the cutoff, so "did the user ever
   churn" is given away by the length of the log. Instead we replay the test situation inside the training data:
   for a cutoff `c`, features only use events up to `c`, and the label is churn in `(c, c + 10 days]`.
   Cutoffs 2018-10-22 to 2018-11-10, about 310,000 rows.
2. **Features of the last 21 days:** activity, page visits per day and page shares over the last 3, 7, 14 and 21
   days, recency, trend, level, platform and gender.
3. **Model:** the mean of a strongly regularized LightGBM and a logistic regression. A user is predicted as churn
   if the probability is above the churn rate of the training rows.
4. **Local validation:** every holdout prediction comes from a model that never saw the user (5 user folds) and
   never saw anything after the holdout cutoff, with a bootstrap 95 % interval.

Our two submissions use the same model and add one thing each to the 21-day features:

| Submission | Extra features |
|---|---|
| `submission_full_history.csv` | the same kind of numbers over the whole history of the user |
| `submission_block.csv` | the source block of the user: the row numbers kept in the parquet files show that the data was built from four separate blocks, and the churn rate differs a lot between them |

## Reproduce

```bash
uv sync
# put the competition files into data/ (see "Data")
uv run python pipeline.py      # the whole pipeline in one file
uv run python -m churn.main    # the same steps as separate modules, with the local validation
```

Both commands write the same two files into `drive/submissions/`.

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
```

## Repository layout

| Path | Content |
|---|---|
| `pipeline.py` | the whole pipeline in one file: from the raw files to the two submissions |
| `src/churn/main.py` | the same pipeline, calling the modules below, plus the local validation |
| `src/churn/data.py` | loading, cleaning (logged-out and guest events), source block of every user |
| `src/churn/labels.py` | cutoff snapshots: who is there at a cutoff and who churns in `(c, c + 10d]` |
| `src/churn/features.py` | features of the last 21 days, of the whole history, and the block columns |
| `src/churn/models.py` | logistic regression, LightGBM and their ensemble |
| `src/churn/validation.py` | user- and time-disjoint holdout with a bootstrap interval |
| `src/churn/submission.py` | building and checking the Kaggle submission |
| `tests/` | unit tests on small synthetic events, no competition data |
| `presentation/` | slides for the defense |
| `report/` | written report |

Not versioned: `data/` (competition files) and `drive/` (generated outputs, submissions, exploratory work).
