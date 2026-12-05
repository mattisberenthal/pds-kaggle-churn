"""Run the whole project: read the data, build the features, check both models locally, write both submissions.

    python -m churn.main

The steps are the same as in pipeline.py (one file), but every step lives in its own module:

    data.py        read the files, clean the events, find the block of every user
    labels.py      who is there at a cutoff, and who churns in the 10 days after it
    features.py    one row of numbers per user and cutoff
    models.py      LightGBM + logistic regression, averaged
    validation.py  the local holdout: new users at a later time
    submission.py  build and check the csv

Two submissions are written into drive/submissions/:

    submission_full_history.csv   21-day features + the whole history of the user
    submission_block.csv          21-day features + the source block of the user
"""

import pandas as pd

from churn.data import DATA_DIR, ROOT, block_starts, clean_events, load_events, load_submission_template, user_blocks
from churn.features import (
    BLOCK_COLS,
    CATEGORICAL,
    add_block_columns,
    add_full_history,
    build_features,
    daily_table,
    full_history_features,
    snapshot_matrix,
    user_static,
)
from churn.labels import TEST_CUTOFF, make_snapshots
from churn.models import make_ensemble
from churn.submission import check_submission, make_submission
from churn.validation import FINAL_CUTOFFS, holdout_predictions, summarize

OUT_DIR = ROOT / "drive" / "submissions"


def validate(matrix, numeric):
    """Check the model on the local holdout and print the result."""
    model = make_ensemble(numeric)
    result = summarize(holdout_predictions(matrix, model, numeric + CATEGORICAL))
    print(
        f"holdout: AUC {result['auc']:.3f} | BA {result['ba']:.3f} "
        f"(95% CI {result['ba_lo']:.3f}-{result['ba_hi']:.3f}) | predicted churn {result['pred_pos']:.1%} | "
        f"{result['n_churners']} churners of {result['n_users']} users"
    )
    return result


def train_and_predict(matrix, X_test, numeric):
    """Train the model on all training rows and return 0/1 predictions for the test rows."""
    columns = numeric + CATEGORICAL
    model = make_ensemble(numeric)
    model.fit(matrix[columns], matrix["label"])
    proba = model.predict_proba(X_test[columns])[:, 1]
    # Threshold = the churn rate of the training rows (about 5%). With 0.5 we would predict almost nobody,
    # and balanced accuracy counts the churners as much as all the others together.
    threshold = matrix["label"].mean()
    return (proba >= threshold).astype(int)


def write_submission(ids, preds, no_events, path):
    """Check the predictions and write the Kaggle file."""
    preds = preds.copy()
    preds[ids.isin(no_events).to_numpy()] = 0  # no logged-in event at all -> the user cannot cancel -> 0
    sub = make_submission(ids, preds)
    check_submission(sub, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print(f"{path.name}: {len(sub)} users, {sub['target'].mean():.1%} predicted as churn")
    return path


def main(data_dir=DATA_DIR, out_dir=OUT_DIR):
    """Run all steps for both models. Returns the paths of the two submission files."""
    # 1. Read the data.
    ids = load_submission_template(data_dir)["id"]  # the users Kaggle scores
    train_events = load_events("train.parquet", data_dir)
    test_events = load_events("test.parquet", data_dir)

    # 2. Find the blocks (before cleaning, because the jumps are found on all rows of the original file).
    starts = block_starts(train_events, test_events)
    print("a block starts at the rows", starts)

    # 3. Clean.
    train_events = clean_events(train_events)
    test_events = clean_events(test_events)
    blocks = pd.concat([user_blocks(train_events, starts), user_blocks(test_events, starts)])
    # One id of the template has only logged-out events (a bucket of 650k events, not a person).
    no_events = set(ids) - set(test_events["userId"].astype(str))

    # 4. Labels: one row per user and training cutoff.
    snapshots = make_snapshots(train_events, FINAL_CUTOFFS)
    print(f"{len(snapshots)} training rows, churn rate {snapshots['label'].mean():.1%}")

    # 5. Features of the last 21 days, for the training rows and for the test users at the real cutoff.
    daily_train = daily_table(train_events)
    daily_test = daily_table(test_events)
    static_train = user_static(train_events)
    static_test = user_static(test_events)
    matrix = snapshot_matrix(daily_train, static_train, snapshots)
    X_test = build_features(daily_test, static_test, ids, TEST_CUTOFF)
    numeric = [col for col in X_test.columns if col not in CATEGORICAL]

    # 6. Model 1: the 21-day features plus the numbers over the whole history.
    print("full-history model")
    history_test = full_history_features(daily_test, static_test, ids, TEST_CUTOFF)
    history_columns = list(history_test.columns)
    matrix_history = add_full_history(matrix, daily_train, static_train)
    validate(matrix_history, numeric + history_columns)
    preds = train_and_predict(matrix_history, X_test.join(history_test), numeric + history_columns)
    path_history = write_submission(ids, preds, no_events, out_dir / "submission_full_history.csv")

    # 7. Model 2: the 21-day features plus three columns that say which block the user is in.
    print("block model")
    matrix = add_block_columns(matrix, matrix["userId"], blocks)
    X_test = add_block_columns(X_test, ids, blocks)
    validate(matrix, numeric + BLOCK_COLS)
    preds = train_and_predict(matrix, X_test, numeric + BLOCK_COLS)
    path_block = write_submission(ids, preds, no_events, out_dir / "submission_block.csv")
    return [path_history, path_block]


if __name__ == "__main__":
    main()
