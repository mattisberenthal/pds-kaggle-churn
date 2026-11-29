"""Training labels: we replay the test situation at earlier cutoff dates.

Train logs stop when a user churns, test logs stop at the cutoff 2018-11-20. If we labeled train users with "did the
user ever churn", the length of the log alone would give the label away. So for every cutoff c we only use what was
known at c, exactly like Kaggle did for the test users:

    seen events: time <= c
    users:       at least one event at or before c, and not churned yet
    label:       1 if the user churns in (c, c + 10 days], else 0
"""

import pandas as pd

CHURN_PAGE = "Cancellation Confirmation"
HORIZON = pd.Timedelta(days=10)
TEST_CUTOFF = pd.Timestamp("2018-11-20")


def observed(events, cutoff):
    """Return the events we can see at the cutoff (the cutoff itself is included, like in the test logs)."""
    return events[events["time"] <= cutoff]


def first_time(events):
    """Return the time of the first event of every user (index: userId as text)."""
    first = events.groupby("userId", observed=True)["time"].min()
    first.index = first.index.astype(str)
    return first


def make_snapshots(events, cutoffs, horizon=HORIZON):
    """Return one row per user and cutoff with the columns userId, cutoff and label."""
    last_event = events["time"].max()
    first_event = first_time(events)
    churn_time = first_time(events[events["page"] == CHURN_PAGE])

    snapshots = []
    for cutoff in pd.to_datetime(list(cutoffs)):
        # If the label window goes past the end of the data, a churn there would be invisible and the label wrong.
        if cutoff + horizon > last_event:
            raise ValueError(f"cutoff {cutoff}: the horizon ends after the last event {last_event}")
        users = first_event.index[first_event <= cutoff]
        churn = churn_time.reindex(users)  # NaT = the user never churns
        alive = churn.isna() | (churn > cutoff)
        label = (churn[alive] <= cutoff + horizon).astype(int)
        snapshots.append(pd.DataFrame({"userId": users[alive], "cutoff": cutoff, "label": label.to_numpy()}))
    return pd.concat(snapshots, ignore_index=True)
