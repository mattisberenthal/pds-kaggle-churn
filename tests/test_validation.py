import numpy as np
import pandas as pd
import pytest

from churn.validation import bootstrap_ba, holdout_predictions, summarize, user_folds

TRAIN = [pd.Timestamp("2018-10-22"), pd.Timestamp("2018-10-25")]
HOLD = pd.Timestamp("2018-11-10")


def make_matrix(n_users=40):
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n_users):
        for c in [*TRAIN, HOLD, pd.Timestamp("2018-11-01")]:  # 11-01: neither train nor holdout
            label = int(rng.random() < 0.3)
            rows.append({"userId": f"u{u}", "cutoff": c, "label": label, "x": label + rng.normal(0, 0.5)})
    return pd.DataFrame(rows)


class Recorder:
    """Fake model: remembers what it was trained on, predicts the feature value itself."""

    seen = []

    def fit(self, X, y):
        Recorder.seen.append(X.assign(label=y.to_numpy()))
        self.rate = y.mean()
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X["x"].to_numpy()))
        return np.c_[1 - p, p]


def run(matrix=None, **kw):
    Recorder.seen = []
    matrix = make_matrix() if matrix is None else matrix
    pred = holdout_predictions(matrix, Recorder(), ["x"], train_cutoffs=TRAIN, holdout_cutoff=HOLD, k=4, **kw)
    return matrix, pred


def test_user_folds_are_balanced_and_reproducible():
    users = [f"u{i}" for i in range(103)]
    folds = user_folds(users, k=5)
    assert folds.index.is_unique and len(folds) == 103
    assert folds.value_counts().max() - folds.value_counts().min() <= 1
    pd.testing.assert_series_equal(folds, user_folds(list(reversed(users)), k=5))


def test_every_holdout_user_is_scored_once():
    matrix, pred = run()
    assert sorted(pred["userId"]) == sorted(matrix.loc[matrix["cutoff"] == HOLD, "userId"])
    assert pred["proba"].notna().all()


def test_fold_models_never_see_the_users_they_score():
    matrix = make_matrix()
    Recorder.seen = []
    pred = holdout_predictions(matrix, Recorder(), ["x", "userId"], train_cutoffs=TRAIN, holdout_cutoff=HOLD, k=4)
    for i, seen in enumerate(Recorder.seen):
        assert not set(seen["userId"]) & set(pred.loc[pred["fold"] == i, "userId"])


def test_fold_models_train_only_on_train_cutoffs():
    matrix = make_matrix()
    Recorder.seen = []
    holdout_predictions(matrix, Recorder(), ["x", "cutoff"], train_cutoffs=TRAIN, holdout_cutoff=HOLD, k=4)
    assert all(set(seen["cutoff"]) <= set(TRAIN) for seen in Recorder.seen)


def test_threshold_is_the_training_churn_rate_of_the_fold():
    matrix = make_matrix()
    Recorder.seen = []
    pred = holdout_predictions(matrix, Recorder(), ["x"], train_cutoffs=TRAIN, holdout_cutoff=HOLD, k=4)
    for i, seen in enumerate(Recorder.seen):
        assert pred.loc[pred["fold"] == i, "threshold"].unique() == pytest.approx([seen["label"].mean()])


def test_train_labels_reaching_into_the_holdout_raise():
    with pytest.raises(ValueError, match="past the holdout cutoff"):
        holdout_predictions(make_matrix(), Recorder(), ["x"], train_cutoffs=[pd.Timestamp("2018-11-05")])


def test_bootstrap_of_perfect_predictions_is_exactly_one():
    y = np.array([0, 0, 1, 1, 0, 1] * 10)
    assert (bootstrap_ba(y, y) == 1).all()


def test_bootstrap_ci_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    yhat = np.where(rng.random(2000) < 0.7, y, 1 - y)
    lo, hi = np.quantile(bootstrap_ba(y, yhat), [0.025, 0.975])
    assert lo < 0.7 < hi


def test_smaller_resamples_spread_more():
    rng = np.random.default_rng(2)
    y = (rng.random(5000) < 0.05).astype(int)
    yhat = np.where(rng.random(5000) < 0.7, y, 1 - y)
    assert bootstrap_ba(y, yhat, size=1000).std() > bootstrap_ba(y, yhat).std()


def test_bootstrap_drops_resamples_without_both_classes():
    y = np.array([1] + [0] * 39)  # one churner: many resamples of 10 rows miss it
    ba = bootstrap_ba(y, y, n=200, size=10)
    assert 0 < len(ba) < 200 and not np.isnan(ba).any()


def test_summarize_reports_metrics():
    _, pred = run()
    s = summarize(pred)
    assert s["n_users"] == 40 and 0.5 < s["auc"] <= 1 and s["ba_lo"] <= s["ba"] <= s["ba_hi"]
