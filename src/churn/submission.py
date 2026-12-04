"""Make the Kaggle submission file (columns id and target) and check that it is valid."""

import pandas as pd


def make_submission(ids, preds):
    """Put the user ids and the 0/1 predictions into the two Kaggle columns."""
    ids = [str(i) for i in ids]
    return pd.DataFrame({"id": ids, "target": preds})


def check_submission(sub, expected_ids):
    """Raise an error unless the submission has exactly one 0/1 prediction for every expected user."""
    valid = (
        list(sub.columns) == ["id", "target"]
        and sorted(sub["id"].astype(str)) == sorted(str(i) for i in expected_ids)
        and pd.api.types.is_integer_dtype(sub["target"])
        and sub["target"].isin([0, 1]).all()
    )
    if not valid:
        raise ValueError("invalid submission")
