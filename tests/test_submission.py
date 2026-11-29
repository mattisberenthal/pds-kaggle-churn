import numpy as np
import pandas as pd
import pytest

from churn.submission import check_submission, make_submission

IDS = ["101", "102", "103"]


def test_valid_submission_passes():
    sub = make_submission(IDS, np.array([0, 1, 0]))
    assert list(sub.columns) == ["id", "target"]
    check_submission(sub, IDS)


def test_ids_are_compared_as_strings():
    # the template has numeric-looking ids, parquet userIds are strings
    check_submission(make_submission([101, 102, 103], np.array([0, 1, 0])), IDS)


def test_rejects_missing_user():
    with pytest.raises(ValueError, match="missing"):
        check_submission(make_submission(IDS[:2], np.array([0, 1])), IDS)


def test_rejects_unknown_user():
    with pytest.raises(ValueError, match="unknown"):
        check_submission(make_submission([*IDS, "999"], np.array([0, 1, 0, 1])), IDS)


def test_rejects_duplicate_user():
    with pytest.raises(ValueError, match="duplicate"):
        check_submission(make_submission(["101", "101", "102", "103"], np.array([0, 0, 1, 0])), IDS)


@pytest.mark.parametrize(
    "preds",
    [np.array([0.0, 1.0, 0.0]), np.array([0, 2, 0]), np.array([0.2, 0.9, 0.4])],
    ids=["float-0/1", "label-2", "probabilities"],
)
def test_rejects_non_binary_or_non_integer_target(preds):
    with pytest.raises(ValueError, match="target"):
        check_submission(make_submission(IDS, preds), IDS)


def test_rejects_wrong_columns():
    sub = pd.DataFrame({"userId": IDS, "target": [0, 1, 0]})
    with pytest.raises(ValueError, match="columns"):
        check_submission(sub, IDS)
