"""Turn the event log into one row of numbers per user at a cutoff.

A model cannot read a log that has a different number of events for every user. So we count the events per user
and day and describe the 21 days before the cutoff with rates per day and shares of all events.

Our two models add one thing each to these 21-day features:

    full history   the same kind of numbers over all days before the cutoff (full_history_features)
    block          which of the four source blocks of the files the user is in (add_block_columns)
"""

import numpy as np
import pandas as pd

from churn.labels import CHURN_PAGE

# These two pages are the churn itself, so they can never be features.
LEAK_PAGES = ["Cancel", CHURN_PAGE]
LOG_START = pd.Timestamp("2018-10-01")  # both logs start here
WINDOWS = [3, 7, 14, 21]  # window lengths in days
CAP = 21  # the 21-day features never look further back than 21 days
DAY = pd.Timedelta(days=1)
# The 17 pages that become features: all pages of a logged-in user except the two leak pages.
PAGES = [
    "About", "Add Friend", "Add to Playlist", "Downgrade", "Error", "Help", "Home", "Logout", "NextSong",
    "Roll Advert", "Save Settings", "Settings", "Submit Downgrade", "Submit Upgrade", "Thumbs Down", "Thumbs Up",
    "Upgrade",
]  # fmt: skip
PLATFORMS = ["iOS", "Windows", "Mac", "Linux"]
GENDERS = ["M", "F"]
CATEGORICAL = ["platform", "gender"]
BLOCK_COLS = ["block_1", "block_2", "block_3"]


def slug(name):
    """Turn a page name into a column name, e.g. "Thumbs Down" -> "Thumbs_Down"."""
    return name.replace(" ", "_")


def divide(a, b):
    """Return a / b, but a missing value (NaN) where b is 0."""
    return a / b.where(b > 0)


def daily_table(events):
    """Count the events of every user per day: one row per user and day, one column per page.

    All features are built from this small table and not from the 17 million events.
    Day d holds the events in (d, d + 1 day]. So for a cutoff at midnight, "day < cutoff" picks exactly the events
    with time <= cutoff, the same rule as in labels.py.
    """
    events = events[~events["page"].isin(LEAK_PAGES)].sort_values("time")
    # minus one microsecond, so that an event at exactly midnight still belongs to the day before
    events = events.assign(day=(events["time"] - pd.Timedelta(microseconds=1)).dt.floor("D"))
    by_day = events.groupby(["userId", "day"], observed=True)

    table = by_day.agg(
        n_events=("page", "size"),
        listen_sec=("length", "sum"),
        n_sessions=("sessionId", "nunique"),
        last_time=("time", "max"),
    )
    # level at the end of the day: 1 = paid, 0 = free
    table["paid"] = (by_day["level"].last().astype(str) == "paid").astype(int)

    page_counts = events.groupby(["userId", "day", "page"], observed=True).size().unstack(fill_value=0)
    page_counts.columns = page_counts.columns.astype(str)
    page_counts = page_counts.reindex(columns=PAGES, fill_value=0)  # a page nobody visited is a column of zeros
    table = table.join(page_counts).reset_index()
    table["userId"] = table["userId"].astype(str)
    return table


def get_platform(user_agent):
    """Read the platform from the user agent text."""
    # iPhone first, because iPhone agents also contain "Mac OS X"
    if "iPhone" in user_agent or "iPad" in user_agent:
        return "iOS"
    if "Windows" in user_agent:
        return "Windows"
    if "Macintosh" in user_agent:
        return "Mac"
    return "Linux"


def user_static(events):
    """Return registration date, platform and gender of every user (index: userId as text).

    These do not change over time, so reading them from the whole log does not leak anything about the future.
    """
    by_user = events.groupby("userId", observed=True)
    static = pd.DataFrame(
        {
            "registration": by_user["registration"].min(),
            "platform": by_user["userAgent"].first().astype(str).apply(get_platform),
            "gender": by_user["gender"].first().astype(str),
        }
    )
    static.index = static.index.astype(str)
    return static


def sum_between(hist, users, column, start, end):
    """Sum of a column per user over the days that lie start to end days before the cutoff (start excluded)."""
    rows = hist[(hist["age"] > start) & (hist["age"] <= end)]
    return rows.groupby("userId")[column].sum().reindex(users, fill_value=0)


def build_features(daily, static, users, cutoff):
    """Return one row of features per user at the cutoff, computed from the 21 days before the cutoff.

    The same function builds the training rows (at the earlier cutoffs) and the test rows (at the real cutoff).
    That is what makes train and test comparable. Users without events in the window get rates of 0.
    """
    users = pd.Index(users, name="userId")

    # the last 21 days before the cutoff, only for our users
    in_window = (daily["day"] < cutoff) & (daily["day"] >= cutoff - CAP * DAY) & daily["userId"].isin(users)
    hist = daily[in_window].copy()
    hist["age"] = (cutoff - hist["day"]).dt.days  # 1 = the day right before the cutoff
    by_user = hist.groupby("userId")
    features = {}

    # recency and current level
    last_event = by_user["last_time"].max()
    features["recency_days"] = ((cutoff - last_event).dt.total_seconds() / 86400).reindex(users).fillna(CAP)
    features["paid_now"] = hist.sort_values("day").groupby("userId")["paid"].last().reindex(users)

    # activity and page visits per day, for every window length
    sum_columns = ["n_events", "listen_sec", "n_sessions"] + PAGES
    for w in WINDOWS:
        window = hist[hist["age"] <= w]
        sums = window.groupby("userId")[sum_columns].sum().reindex(users, fill_value=0)
        features[f"active_ratio_{w}"] = window.groupby("userId").size().reindex(users, fill_value=0) / w
        features[f"events_pd_{w}"] = sums["n_events"] / w
        features[f"listen_h_pd_{w}"] = sums["listen_sec"] / 3600 / w
        features[f"sessions_pd_{w}"] = sums["n_sessions"] / w
        for page in PAGES:
            features[f"{slug(page)}_pd_{w}"] = sums[page] / w

    # shares and ratios over the whole 21 days
    sums_21 = by_user[sum_columns].sum().reindex(users, fill_value=0)
    for page in PAGES:
        features[f"share_{slug(page)}_{CAP}"] = divide(sums_21[page], sums_21["n_events"])
    features[f"songs_per_session_{CAP}"] = divide(sums_21["NextSong"], sums_21["n_sessions"])
    thumbs = sums_21["Thumbs Up"] + sums_21["Thumbs Down"]
    features[f"thumbs_down_ratio_{CAP}"] = divide(sums_21["Thumbs Down"], thumbs)
    active_days = by_user.size().reindex(users, fill_value=0)
    features[f"paid_day_ratio_{CAP}"] = divide(by_user["paid"].sum().reindex(users), active_days)
    features[f"level_changed_{CAP}"] = (by_user["paid"].nunique().reindex(users, fill_value=1) > 1).astype(int)

    # trend: log rate of the most recent days minus log rate of the days before (negative = slowing down)
    for column, name in [("n_events", "events"), ("NextSong", "songs")]:
        last_7 = sum_between(hist, users, column, 0, 7) / 7
        before_7 = sum_between(hist, users, column, 7, 14) / 7
        features[f"trend_{name}_7v7"] = np.log1p(last_7) - np.log1p(before_7)
        last_3 = sum_between(hist, users, column, 0, 3) / 3
        before_4 = sum_between(hist, users, column, 3, 7) / 4
        features[f"trend_{name}_3v4"] = np.log1p(last_3) - np.log1p(before_4)

    # days since the last visit of each page (22 = not visited in the window)
    for page in PAGES:
        visited = hist[hist[page] > 0]
        features[f"days_since_{slug(page)}"] = visited.groupby("userId")["age"].min().reindex(users).fillna(CAP + 1)

    # attributes that do not change
    static_now = static.reindex(users)
    features["platform"] = pd.Categorical(static_now["platform"], PLATFORMS)
    features["gender"] = pd.Categorical(static_now["gender"], GENDERS)
    return pd.DataFrame(features, index=users)


def snapshot_matrix(daily, static, snaps):
    """Build the features of every snapshot (one row per user and cutoff) and add the columns cutoff and label."""
    parts = []
    for cutoff, snap in snaps.groupby("cutoff"):
        X = build_features(daily, static, snap["userId"], cutoff)
        X["cutoff"] = cutoff
        X["label"] = snap["label"].to_numpy()
        parts.append(X.reset_index())
    return pd.concat(parts, ignore_index=True)


def full_history_features(daily, static, users, cutoff):
    """Return the same kind of numbers as build_features, but over ALL days before the cutoff, not only 21.

    A longer history measures the habits of a user with less noise. The price: counts and the number of observed
    days grow with the date of the cutoff, and the test cutoff is later than every training cutoff.
    """
    users = pd.Index(users, name="userId")
    hist = daily[(daily["day"] < cutoff) & daily["userId"].isin(users)].copy()
    hist["age"] = (cutoff - hist["day"]).dt.days
    by_user = hist.groupby("userId")

    # days the user could be observed: since the start of the log or since the registration, whichever is later
    since_registration = np.ceil((cutoff - static["registration"].reindex(users)).dt.total_seconds() / 86400)
    obs_days = np.minimum((cutoff - LOG_START).days, since_registration.fillna(np.inf))
    obs_days = np.maximum(obs_days, by_user["age"].max().reindex(users).fillna(0)).clip(lower=1)

    # the counts over the whole history
    counts = by_user[["n_events", "n_sessions", "listen_sec"] + PAGES].sum().reindex(users, fill_value=0).astype(float)
    counts["listen_sec"] = counts["listen_sec"] / 3600  # hours
    counts["active_days"] = by_user.size().reindex(users, fill_value=0).astype(float)
    counted = ["n_events", "n_sessions", "listen_sec", "active_days"] + PAGES
    features = {}

    # rates: count per observed day
    for column in counted:
        features[f"fh_{slug(column)}_pd"] = counts[column] / obs_days

    # shares and ratios
    for page in PAGES:
        features[f"fh_share_{slug(page)}"] = divide(counts[page], counts["n_events"])
    features["fh_songs_per_session"] = divide(counts["NextSong"], counts["n_sessions"])
    thumbs = counts["Thumbs Up"] + counts["Thumbs Down"]
    features["fh_thumbs_down_ratio"] = divide(counts["Thumbs Down"], thumbs)
    features["fh_paid_day_ratio"] = by_user["paid"].mean().reindex(users)
    features["fh_level_changed"] = (by_user["paid"].nunique().reindex(users, fill_value=1) > 1).astype(int)

    # trend: the last 7 days against the user's own long-run level (negative = quieter than usual)
    last_7 = hist[hist["age"] <= 7].groupby("userId")[["n_events", "NextSong"]].sum().reindex(users, fill_value=0) / 7
    features["fh_events_7_vs_all"] = np.log1p(last_7["n_events"]) - np.log1p(features["fh_n_events_pd"])
    features["fh_songs_7_vs_all"] = np.log1p(last_7["NextSong"]) - np.log1p(features["fh_NextSong_pd"])

    # the raw counts and the number of observed days (these give away the date of the cutoff the most)
    for column in counted:
        features[f"fh_n_{slug(column)}"] = counts[column]
    features["fh_obs_days"] = obs_days
    return pd.DataFrame(features, index=users)


def add_full_history(matrix, daily, static):
    """Add the whole-history features to every training row, each computed at the cutoff of the row."""
    parts = []
    for cutoff, rows in matrix.groupby("cutoff"):
        history = full_history_features(daily, static, rows["userId"], cutoff).reset_index()
        history["cutoff"] = cutoff
        parts.append(history)
    return matrix.merge(pd.concat(parts), on=["userId", "cutoff"], how="left")


def add_block_columns(X, users, blocks):
    """Add the block of every user as three 0/1 columns (block 0 = all three are 0).

    Args:
        X: a feature table, one row per entry of users.
        users: the user id of every row of X.
        blocks: the output of data.user_blocks.
    """
    block = blocks.reindex(users.astype(str)).to_numpy()
    for k in [1, 2, 3]:
        X[f"block_{k}"] = (block == k).astype(float)
    return X
