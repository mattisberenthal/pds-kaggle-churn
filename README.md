# Churn prediction: `churn-prediction-26-27`

Predict which users of a music streaming service cancel their subscription in the 10 days after 2018-11-20.

The data is a clickstream log, one row per event. A user churns by visiting the page `Cancellation Confirmation`.
We predict 0 or 1 for each of the 2,904 test users, and the metric is balanced accuracy.

## Approach

1. **Clean.** Events of logged-out users and guests exist only in the test file, so they are removed.
2. **Label.** A training log ends when the user churns, a test log ends at the cutoff, so the length of a log
   gives the label away. We therefore rebuild the test situation inside the training data: for each of 20 daily
   cutoffs (2018-10-22 to 2018-11-10), every user who has not churned yet gets one row, labelled 1 if the user
   churns in the next 10 days. This gives 309,566 rows.
3. **Features.** 130 features from the 21 days before the cutoff: activity, page visits per day and page shares
   over windows of 3, 7, 14 and 21 days, recency, trend, subscription level, platform and gender.
4. **Model.** The mean of the predicted probabilities of a logistic regression and a LightGBM, both strongly
   regularized. A user is predicted to churn if the probability is at least the churn rate of the training rows.
5. **Validation.** Fit on the cutoffs 22 to 31 Oct, score the cutoff 10 Nov, with 5 user folds. Every holdout
   prediction comes from a model that never saw the user and nothing after the holdout cutoff.

## Results

Both submissions use the same model and add one thing to the 130 features.

| Submission | Added features | Features | Balanced accuracy (local holdout) |
|---|---|---|---|
| `submission_full_history.csv` | the same kind of numbers over the whole history of the user | 196 | 0.698 |
| `submission_block.csv` | the source block of the user, recovered from the row order of the files | 133 | 0.719 |

The 95 % interval is about ±0.02. With the 130 features alone the model reaches 0.685. The feature set matters
more than the model: logistic regression, LightGBM and their mean are within 0.01 of each other on every set.

Details are in `report/report.docx` and `presentation/defense_deck.pptx`.

## Reproduce

```bash
uv sync
kaggle competitions download -c churn-prediction-26-27 -p data
cd data && unzip churn-prediction-26-27.zip && cd ..
uv run python pipeline.py      # the whole pipeline in one file
uv run python -m churn.main    # the same steps as separate modules, with the local validation
```

`data/` must contain `train.parquet`, `test.parquet` and `example_submission.csv`. Both commands write the same
two files into `submissions/`.

Checks: `uv run ruff check .` and `uv run pytest`.

## Repository layout

| Path | Content |
|---|---|
| `pipeline.py` | the whole pipeline in one file |
| `src/churn/main.py` | the same pipeline from the modules below, plus the local validation |
| `src/churn/data.py` | loading, cleaning, source block of every user |
| `src/churn/labels.py` | one labelled row per user and cutoff |
| `src/churn/features.py` | features of the last 21 days, of the whole history, and the block columns |
| `src/churn/models.py` | logistic regression, LightGBM and their ensemble |
| `src/churn/validation.py` | holdout with user folds and a bootstrap interval |
| `src/churn/submission.py` | building and checking the Kaggle submission |
| `tests/` | unit tests on small synthetic events |
| `report/` | written report |
| `presentation/` | slides for the defense |

Not versioned: `data/` (competition files) and `submissions/` (the generated csv files).
