import numpy as np
import pandas as pd
import pytest

from churn.features import (
    BLOCK_COLS,
    CAP,
    PAGES,
    add_block_columns,
    add_full_history,
    build_features,
    daily_table,
    full_history_features,
    snapshot_matrix,
    user_static,
)
from churn.labels import CHURN_PAGE

C = pd.Timestamp("2018-11-01")  # midnight cutoff
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
REG = pd.Timestamp("2018-09-01")
UA_WIN = "Mozilla/5.0 (Windows NT 6.1; WOW64) AppleWebKit/537.36"
UA_IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 7_1_2 like Mac OS X) AppleWebKit/537.51.2"
UA_MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_9_4) AppleWebKit/537.36"


def event(user, t, page="NextSong", level="free", session=1, ua=UA_WIN, gender="M"):
    return {
        "userId": user,
        "auth": "Logged In",
        "page": page,
        "time": t,
        "sessionId": session,
        "level": level,
        "length": 200.0 if page == "NextSong" else np.nan,
        "registration": REG,
        "userAgent": ua,
        "gender": gender,
    }


def frame(rows):
    return pd.DataFrame(rows)


# a: steady listener. b: one song five days ago, on an iPhone. c: a single event exactly at the cutoff.
BASE = [
    event("a", C - H),
    event("a", C - D - H, page="Thumbs Down"),
    event("a", C - 2 * D - H, page="Thumbs Up"),
    event("a", C - 10 * D - H),
    event("b", C - 5 * D - H, ua=UA_IPHONE, gender="F"),
    event("c", C, ua=UA_MAC),
]
USERS = ["a", "b", "c"]


def features(rows, cutoff=C, users=USERS):
    ev = frame(rows)
    return build_features(daily_table(ev), user_static(ev), users, cutoff)


def full_history(rows, cutoff=C, users=USERS):
    ev = frame(rows)
    return full_history_features(daily_table(ev), user_static(ev), users, cutoff)


def test_events_after_cutoff_do_not_change_features():
    future = [
        event("a", C + H, level="paid"),
        event("a", C + 2 * D, page="Downgrade", level="paid"),
        event("b", C + 3 * D, page="Thumbs Down", ua=UA_IPHONE, gender="F"),
        event("b", C + 4 * D, page="Cancel", ua=UA_IPHONE, gender="F"),
        event("b", C + 4 * D, page=CHURN_PAGE, ua=UA_IPHONE, gender="F"),
    ]
    pd.testing.assert_frame_equal(features(BASE), features(BASE + future))
    pd.testing.assert_frame_equal(full_history(BASE), full_history(BASE + future))


def test_events_older_than_cap_are_ignored():
    old = [
        event("a", C - CAP * D, page="Thumbs Down"),  # exactly at the window edge: outside (c - CAP, c]
        event("a", C - (CAP + 5) * D),
        event("b", C - (CAP + 1) * D, ua=UA_IPHONE, gender="F"),
    ]
    pd.testing.assert_frame_equal(features(BASE), features(BASE + old))


def test_event_exactly_at_cutoff_is_seen():
    c = features(BASE).loc["c"]
    assert c["recency_days"] == 0
    assert c["events_pd_3"] == pytest.approx(1 / 3)


def test_rates_and_shares_over_the_window():
    rows = [event("u", C - k * D + 12 * H) for k in range(1, 8)] + [event("u", C - 3 * D + 13 * H, page="Thumbs Up")]
    u = features(rows, users=["u"]).loc["u"]
    assert u["NextSong_pd_7"] == pytest.approx(1.0)
    assert u["active_ratio_7"] == pytest.approx(1.0)
    assert u["active_ratio_21"] == pytest.approx(7 / 21)
    assert u["events_pd_21"] == pytest.approx(8 / 21)
    assert u["share_NextSong_21"] == pytest.approx(7 / 8)
    assert u["thumbs_down_ratio_21"] == 0
    assert u["days_since_Thumbs_Up"] == 3


def test_trend_is_negative_when_activity_drops():
    busy_then_quiet = [event("u", C - k * D - H) for k in range(8, 15) for _ in range(5)] + [event("u", C - H)]
    assert features(busy_then_quiet, users=["u"]).loc["u", "trend_events_7v7"] < 0


def test_user_without_events_in_window_gets_neutral_values():
    u = features([event("u", C - 30 * D)], users=["u"]).loc["u"]
    assert u["recency_days"] == CAP
    assert u["active_ratio_21"] == 0
    assert u["events_pd_21"] == 0
    assert u["days_since_NextSong"] == CAP + 1
    assert np.isnan(u["paid_now"])


def test_leak_pages_never_become_features():
    rows = [*BASE, event("a", C - 3 * D, page="Cancel"), event("a", C - 3 * D, page=CHURN_PAGE)]
    daily = daily_table(frame(rows))
    assert "Cancel" not in daily.columns and CHURN_PAGE not in daily.columns
    assert not [col for col in features(rows).columns if "Cancel" in col]
    assert not [col for col in full_history(rows).columns if "Cancel" in col]


def test_daily_table_has_a_column_for_every_page():
    # a page nobody visited is a column of zeros, so train and test always get the same features
    daily = daily_table(frame(BASE))
    assert set(PAGES) <= set(daily.columns)
    assert (daily["Downgrade"] == 0).all()


def test_level_platform_and_gender():
    X = features(BASE + [event("a", C - 2 * H, level="paid")])
    assert X.loc["a", "paid_now"] == 0  # the latest event (C - 1h) is still free
    X = features(BASE + [event("a", C - H / 2, level="paid")])
    assert X.loc["a", "paid_now"] == 1
    assert list(X["platform"]) == ["Windows", "iOS", "Mac"]
    assert list(X["gender"]) == ["M", "F", "M"]


def test_snapshot_matrix_stacks_cutoffs_with_labels():
    ev = frame(BASE)
    snaps = pd.DataFrame(
        {"userId": ["a", "b", "a"], "cutoff": [C, C, C - 3 * D], "label": [1, 0, 0]},
    )
    M = snapshot_matrix(daily_table(ev), user_static(ev), snaps)
    assert len(M) == 3
    assert M.set_index(["userId", "cutoff"])["label"].to_dict() == {("a", C - 3 * D): 0, ("a", C): 1, ("b", C): 0}


def test_full_history_counts_all_days_before_the_cutoff():
    # one song per day on the 30 days before the cutoff, and one Thumbs Up 25 days ago (outside the 21-day window)
    rows = [event("u", C - k * D + 12 * H) for k in range(1, 31)] + [event("u", C - 25 * D + 13 * H, page="Thumbs Up")]
    u = full_history(rows, users=["u"]).loc["u"]
    assert u["fh_obs_days"] == 31  # the log starts on 1 October, 31 days before the cutoff
    assert u["fh_n_NextSong"] == 30
    assert u["fh_n_Thumbs_Up"] == 1
    assert u["fh_n_active_days"] == 30
    assert u["fh_NextSong_pd"] == pytest.approx(30 / 31)
    assert u["fh_share_NextSong"] == pytest.approx(30 / 31)


def test_full_history_of_a_new_user_starts_at_the_registration():
    new = event("u", C - 2 * D + H)
    new["registration"] = C - 2 * D
    u = full_history([new], users=["u"]).loc["u"]
    assert u["fh_obs_days"] == 2
    assert u["fh_n_events_pd"] == pytest.approx(1 / 2)


def test_add_full_history_uses_the_cutoff_of_each_row():
    ev = frame(BASE)
    daily = daily_table(ev)
    static = user_static(ev)
    snaps = pd.DataFrame({"userId": ["a", "a"], "cutoff": [C, C - 5 * D], "label": [0, 0]})
    M = add_full_history(snapshot_matrix(daily, static, snaps), daily, static)
    counts = M.set_index("cutoff")["fh_n_n_events"]
    assert counts[C] == 4 and counts[C - 5 * D] == 1


def test_block_columns_are_one_per_block_after_the_first():
    blocks = pd.Series([0, 1, 3], index=["a", "b", "c"])
    X = add_block_columns(pd.DataFrame(index=USERS), pd.Series(USERS), blocks)
    assert X[BLOCK_COLS].to_numpy().tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 1]]
