import pandas as pd
import pytest

from churn.labels import CHURN_PAGE, make_snapshots, observed

T0 = pd.Timestamp("2018-10-01")


def day(d: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(days=d)


def make_events(rows: list[tuple[str, float, str]]) -> pd.DataFrame:
    """rows: (userId, day offset from T0, page)."""
    return pd.DataFrame(
        {
            "userId": [u for u, _, _ in rows],
            "time": [day(d) for _, d, _ in rows],
            "page": [p for _, _, p in rows],
        }
    )


# Cutoff on day 20, horizon 10 days -> label window (day 20, day 30]. Data runs until day 40.
CUTOFF = day(20)
EVENTS = make_events(
    [
        ("stays", 5, "NextSong"),
        ("stays", 39, "NextSong"),
        ("churns_soon", 5, "NextSong"),
        ("churns_soon", 25, CHURN_PAGE),
        ("churns_late", 5, "NextSong"),
        ("churns_late", 35, CHURN_PAGE),
        ("churned_before", 5, "NextSong"),
        ("churned_before", 15, CHURN_PAGE),
        ("churns_at_cutoff", 5, "NextSong"),
        ("churns_at_cutoff", 20, CHURN_PAGE),
        ("churns_at_horizon_end", 5, "NextSong"),
        ("churns_at_horizon_end", 30, CHURN_PAGE),
        ("joins_later", 22, "NextSong"),
        ("joins_later", 40, "NextSong"),
    ]
)


def labels_at(cutoff=CUTOFF, events=EVENTS) -> dict[str, int]:
    snap = make_snapshots(events, [cutoff])
    return dict(zip(snap["userId"], snap["label"]))


def test_churn_inside_horizon_is_positive():
    assert labels_at()["churns_soon"] == 1


def test_churn_after_horizon_is_negative():
    assert labels_at()["churns_late"] == 0


def test_user_who_never_churns_is_negative():
    assert labels_at()["stays"] == 0


def test_horizon_end_is_inclusive():
    assert labels_at()["churns_at_horizon_end"] == 1


def test_user_who_churned_before_cutoff_is_excluded():
    # test users have not churned before the cutoff, so the training population must not contain such users
    assert "churned_before" not in labels_at()


def test_churn_exactly_at_cutoff_counts_as_already_churned():
    # observation includes the cutoff instant (test logs run up to 2018-11-20 00:00:00 inclusive)
    assert "churns_at_cutoff" not in labels_at()


def test_user_without_events_before_cutoff_is_excluded():
    assert "joins_later" not in labels_at()


def test_population_never_sees_its_own_churn_event():
    # the core leakage invariant: nothing a model observes at the cutoff may contain the label event
    snap = make_snapshots(EVENTS, [CUTOFF])
    seen = observed(EVENTS, CUTOFF)
    seen = seen[seen["userId"].isin(snap["userId"])]
    assert not (seen["page"] == CHURN_PAGE).any()


def test_observed_includes_cutoff_and_excludes_future():
    seen = observed(EVENTS, CUTOFF)
    assert seen["time"].max() == CUTOFF
    assert (seen["time"] <= CUTOFF).all()


def test_snapshots_stack_one_row_per_user_and_cutoff():
    snap = make_snapshots(EVENTS, [day(10), CUTOFF])
    assert not snap.duplicated(["userId", "cutoff"]).any()
    # "churned_before" is still alive at day 10 and churns on day 15: positive there, gone at day 20
    early = snap[snap["cutoff"] == day(10)].set_index("userId")["label"]
    assert early["churned_before"] == 1
    assert "churned_before" not in set(snap.loc[snap["cutoff"] == CUTOFF, "userId"])


def test_cutoff_whose_label_window_leaves_the_data_raises():
    # a user churning after the end of the log would silently get label 0
    with pytest.raises(ValueError, match="horizon"):
        make_snapshots(EVENTS, [day(35)])


def test_works_on_categorical_user_ids():
    # load_events returns string columns as categoricals
    events = EVENTS.astype({"userId": "category", "page": "category"})
    assert labels_at(events=events) == labels_at()
