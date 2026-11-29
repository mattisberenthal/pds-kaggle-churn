"""Make the Kaggle submission file (columns id and target) and check that it is valid."""

import pandas as pd


def make_submission(ids, preds):
    """Put the user ids and the 0/1 predictions into the two Kaggle columns."""
    ids = [str(i) for i in ids]
    return pd.DataFrame({"id": ids, "target": preds})


def check_submission(sub, expected_ids):
    """Raise an error unless the submission has exactly one 0/1 prediction for every expected user."""
    if list(sub.columns) != ["id", "target"]:
        raise ValueError(f"columns must be id and target, got {list(sub.columns)}")

    ids = sub["id"].astype(str)
    expected = set(str(i) for i in expected_ids)
    problems = []
    if ids.duplicated().any():
        problems.append(f"{ids.duplicated().sum()} duplicate ids")
    missing = expected - set(ids)
    if missing:
        problems.append(f"{len(missing)} missing ids, e.g. {sorted(missing)[:3]}")
    unknown = set(ids) - expected
    if unknown:
        problems.append(f"{len(unknown)} unknown ids, e.g. {sorted(unknown)[:3]}")
    target = sub["target"]
    if not pd.api.types.is_integer_dtype(target) or not target.isin([0, 1]).all():
        problems.append(f"target must be the integers 0 or 1, got {target.dtype}")
    if problems:
        raise ValueError("invalid submission: " + "; ".join(problems))
