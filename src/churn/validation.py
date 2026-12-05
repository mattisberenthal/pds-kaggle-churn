"""Local evaluation that copies the Kaggle split: new users, at a later time.

The test users are users the model has never seen, scored at a cutoff after all training data. Our holdout does
the same:

    training rows: snapshots at TRAIN_CUTOFFS (their label windows end before the holdout cutoff)
    holdout rows:  snapshots at HOLDOUT_CUTOFF, each predicted by a model trained on the other user folds

So every holdout user gets exactly one prediction, from a model that saw neither this user nor anything after the
holdout cutoff. The public leaderboard has only about 90 churners, so its score moves by about 0.03 by chance alone.
That is why we decide on this holdout and its bootstrap interval, not on the leaderboard.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TRAIN_CUTOFFS = pd.date_range("2018-10-22", "2018-10-31", freq="D")
HOLDOUT_CUTOFF = pd.Timestamp("2018-11-10")
FINAL_CUTOFFS = pd.date_range("2018-10-22", "2018-11-10", freq="D")  # the final model trains on all of them
N_FOLDS = 5
SEED = 42


def user_folds(users, k=N_FOLDS, seed=SEED):
    """Put every user into one of k folds of about the same size. The same seed always gives the same folds."""
    users = sorted(set(pd.Series(users).astype(str)))
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(users)) % k
    return pd.Series(folds, index=users, name="fold")


def holdout_predictions(matrix, model, columns, train_cutoffs=TRAIN_CUTOFFS, holdout_cutoff=HOLDOUT_CUTOFF, k=N_FOLDS):
    """Predict every holdout user once, with a model that never saw this user.

    Args:
        matrix: the output of features.snapshot_matrix.
        model: a model with fit and predict_proba. It is fitted again from scratch for every fold.
        columns: the feature columns the model gets.
        train_cutoffs: the cutoffs the fold models train on.
        holdout_cutoff: the cutoff we score.
        k: the number of user folds.

    Returns:
        A table with userId, label, fold, proba and threshold. The threshold is the churn rate of the training rows
        of the fold.
    """
    train_cutoffs = pd.to_datetime(list(train_cutoffs))
    last_label_day = train_cutoffs.max() + pd.Timedelta(days=10)
    if last_label_day > holdout_cutoff:
        raise ValueError("the train labels reach past the holdout cutoff")

    train = matrix[matrix["cutoff"].isin(train_cutoffs)].reset_index(drop=True)
    hold = matrix[matrix["cutoff"] == holdout_cutoff].reset_index(drop=True)
    folds = user_folds(matrix["userId"], k)
    train_fold = folds.reindex(train["userId"].astype(str)).to_numpy()
    hold_fold = folds.reindex(hold["userId"].astype(str)).to_numpy()

    result = hold[["userId", "label"]].copy()
    result["fold"] = hold_fold
    result["proba"] = np.nan
    result["threshold"] = np.nan
    for i in range(k):
        fit_rows = train_fold != i
        score_rows = hold_fold == i
        model.fit(train.loc[fit_rows, columns], train.loc[fit_rows, "label"])
        result.loc[score_rows, "proba"] = model.predict_proba(hold.loc[score_rows, columns])[:, 1]
        result.loc[score_rows, "threshold"] = train.loc[fit_rows, "label"].mean()
    return result


def bootstrap_ba(y, yhat, n=1000, size=None, seed=SEED):
    """Balanced accuracy on n random resamples of the rows (drawn with replacement).

    The spread of these values shows how much the score moves by chance. With size = the number of leaderboard
    users, it shows how noisy the leaderboard is. Resamples without a churner or without a non-churner are skipped,
    because balanced accuracy needs both classes.
    """
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    if size is None:
        size = len(y)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(y), size=(n, size))  # each row = the row numbers of one resample

    scores = []
    for rows in samples:
        if y[rows].min() == y[rows].max():
            continue
        scores.append(balanced_accuracy_score(y[rows], yhat[rows]))
    return np.array(scores)


def summarize(pred):
    """Score the holdout predictions: AUC, balanced accuracy with a 95% interval, share predicted as churn."""
    y = pred["label"].to_numpy()
    yhat = (pred["proba"] >= pred["threshold"]).astype(int).to_numpy()
    ba_values = bootstrap_ba(y, yhat)
    return {
        "n_users": len(y),
        "n_churners": int(y.sum()),
        "auc": roc_auc_score(y, pred["proba"]),
        "ba": balanced_accuracy_score(y, yhat),
        "ba_lo": np.quantile(ba_values, 0.025),
        "ba_hi": np.quantile(ba_values, 0.975),
        "pred_pos": yhat.mean(),
        "threshold": pred["threshold"].mean(),
    }
