# Churn prediction: `churn-prediction-26-27`

We predict which users of a music streaming service cancel in the 10 days after 2018-11-20.

The data is an event log, one row per event. A user churns by visiting the page `Cancellation Confirmation`.
The metric is balanced accuracy.

## How it works

1. **Clean.** Keep only the events of logged-in users.
2. **Label.** For 20 daily cutoffs, every user who has not churned yet gets one row, labelled 1 if the user
   churns in the next 10 days.
3. **Features.** 130 numbers per row, computed from the 21 days before the cutoff.
4. **Model.** The mean of a logistic regression and a LightGBM. A user is predicted to churn if the probability
   is at least the churn rate of the training rows.
5. **Validation.** Train on earlier cutoffs and score a later one, on users the model has never seen.

## Results

Balanced accuracy of the two submissions:

| Submission | Added to the 130 features | Local holdout | Public | Private |
|---|---|---|---|---|
| `submission_full_history.csv` | the whole history of the user | 0.698 | 0.690 | 0.648 |
| `submission_block.csv` | the source block of the user | 0.719 | 0.708 | 0.667 |

On Kaggle the same two files were submitted as `full_history.csv` and `newidea.csv`.

Details are in `report/report.pdf` and `presentation/defense_deck.pptx`.

## Run

```bash
uv sync
uv run python pipeline.py      # the whole pipeline in one file
uv run python -m churn.main    # the same steps as modules, with the local validation
uv run pytest
```

`data/` must contain `train.parquet`, `test.parquet` and `example_submission.csv` from Kaggle. Both commands
write the two csv files into `submissions/`.

## Files

| Path | Content |
|---|---|
| `pipeline.py` | the whole pipeline in one file |
| `src/churn/` | the same pipeline as modules, plus the local validation |
| `tests/` | unit tests |
| `report/` | written report |
| `presentation/` | slides for the defense |
