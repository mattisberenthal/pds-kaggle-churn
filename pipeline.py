"""The whole pipeline in one file: load, clean, features, train, write the csv.

It writes our two final submissions into drive/submissions/. Both use the same two models and the same threshold,
only the features differ:

    submission_full_history.csv   behaviour of the last 21 days + the whole history of the user
    submission_block.csv          behaviour of the last 21 days + the source block of the user

Run it from the project folder (the data has to be in data/):

    uv run python pipeline.py

The steps, in the order of the code below:

    1. load      read train.parquet and test.parquet
    2. blocks    find the four blocks the files were built from and the block of every user
    3. clean     keep only the events of logged-in users
    4. labels    for every training cutoff: who is still there, and who churns in the next 10 days
    5. features  one row of numbers per user and cutoff, from the 21 days before the cutoff
                 (5b: the extra features over the whole history)
    6. train     LightGBM + logistic regression, the mean of their two probabilities
    7. predict   test users at the real cutoff, 1 if the probability is above the training churn rate
    8. csv       columns id and target

This file has no local evaluation (holdout, confidence interval). It only shows how a submission is made.
The same steps as separate modules, with the evaluation, are in src/churn/ (python -m churn.main).
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "drive" / "submissions"

# ---------------------------------------------------------------- settings
CHURN_PAGE = "Cancellation Confirmation"  # a user who visits this page has churned
LEAK_PAGES = ["Cancel", CHURN_PAGE]  # these two pages are the churn itself, so they can never be features
HORIZON = pd.Timedelta(days=10)  # we predict churn in the 10 days after the cutoff
TEST_CUTOFF = pd.Timestamp("2018-11-20")  # the test logs end here
LOG_START = pd.Timestamp("2018-10-01")  # both logs start here
TRAIN_CUTOFFS = pd.date_range("2018-10-22", "2018-11-10", freq="D")  # 20 earlier dates we train on

EVENT_COLS = ["userId", "auth", "page", "time", "sessionId", "level", "length", "registration", "userAgent", "gender"]
TEXT_COLS = ["userId", "auth", "page", "level", "userAgent", "gender"]
KEEP_AUTH = ["Logged In", "Cancelled"]  # "Cancelled" is the auth value of the churn event, so it has to stay

WINDOWS = [3, 7, 14, 21]  # window lengths in days
CAP = 21  # we never look further back than 21 days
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

# Strong regularization: churn is close to a random draw, so the labels are very noisy.
LOGREG_C = 0.01
LGB_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_child_samples": 400,  # about 20 churners per leaf at a 5% churn rate
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 8,
    "verbose": -1,
}


# ---------------------------------------------------------------- 1. load
def load_events(name):
    """Read one event log. One row is one event (a click) of one user."""
    # read_dictionary loads the text columns as categories, otherwise 17 million rows do not fit into memory
    events = pd.read_parquet(DATA_DIR / name, columns=EVENT_COLS, read_dictionary=TEXT_COLS)
    # The files kept the row number each event had in the file they were cut from. We need it for the blocks.
    events["row"] = events.index
    return events.reset_index(drop=True)


# ---------------------------------------------------------------- 2. blocks
def block_starts(train, test):
    """Return the row numbers where a new block starts.

    Train and test were cut from one file. If we put the events back into the order of that file, the time
    normally goes up. At three places it jumps back to the start of the period: there a new block begins.
    So the original file was four time-sorted blocks, one after the other.
    """
    both = pd.concat([train[["row", "time"]], test[["row", "time"]]]).sort_values("row")
    row = both["row"].to_numpy()
    time = both["time"].to_numpy()
    jumps_back = time[1:] < time[:-1]  # True where an event is earlier than the event before it
    return [int(row[0])] + [int(r) for r in row[1:][jumps_back]]


def user_blocks(events, starts):
    """Return the block (0 to 3) of every user. Every user has all events in one block."""
    block = events["row"] * 0
    for start in starts[1:]:
        block = block + (events["row"] >= start)  # one block further for every start we passed
    blocks = block.groupby(events["userId"], observed=True).first()
    blocks.index = blocks.index.astype(str)
    return blocks


def add_block_columns(X, users, blocks):
    """Add the block of every user as three 0/1 columns (block 0 = all three are 0)."""
    block = blocks.reindex(users.astype(str)).to_numpy()
    for k in [1, 2, 3]:
        X[f"block_{k}"] = (block == k).astype(float)
    return X


# ---------------------------------------------------------------- 3. clean
def clean_events(events):
    """Keep only the events of logged-in users.

    Logged Out, Guest, Login and Register events only exist in the test log. With them, page shares like Home
    would look much bigger in test than in train.
    """
    keep = events["auth"].isin(KEEP_AUTH)
    return events[keep].reset_index(drop=True)


# ---------------------------------------------------------------- 4. labels
def first_time(events):
    """Return the time of the first event of every user."""
    first = events.groupby("userId", observed=True)["time"].min()
    first.index = first.index.astype(str)
    return first


def make_snapshots(events, cutoffs):
    """Return one row per user and cutoff with the columns userId, cutoff and label.

    Train logs stop when a user churns, test logs stop at the cutoff. So "did the user ever churn" would be
    given away by the length of the log. Instead we replay the test situation at earlier dates:
    at cutoff c we take every user who has an event up to c and has not churned yet,
    and the label is 1 if the user churns in the 10 days after c.
    """
    first_event = first_time(events)
    churn_time = first_time(events[events["page"] == CHURN_PAGE])

    snapshots = []
    for cutoff in cutoffs:
        users = first_event.index[first_event <= cutoff]
        churn = churn_time.reindex(users)  # NaT = the user never churns
        alive = churn.isna() | (churn > cutoff)
        label = (churn[alive] <= cutoff + HORIZON).astype(int)
        snapshots.append(pd.DataFrame({"userId": users[alive], "cutoff": cutoff, "label": label.to_numpy()}))
    return pd.concat(snapshots, ignore_index=True)


# ---------------------------------------------------------------- 5. features
def slug(name):
    """Turn a page name into a column name, e.g. "Thumbs Down" -> "Thumbs_Down"."""
    return name.replace(" ", "_")


def divide(a, b):
    """Return a / b, but a missing value (NaN) where b is 0."""
    return a / b.where(b > 0)


def daily_table(events):
    """Count the events of every user per day: one row per user and day, one column per page.

    All features are built from this small table and not from the 17 million events.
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
    """Return registration date, platform and gender of every user. These do not change over time."""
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
    That is what makes train and test comparable.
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


# ---------------------------------------------------------------- 5b. features over the whole history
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


# ---------------------------------------------------------------- 6. train and 7. predict
def signed_log1p(X):
    """Fill missing values with 0 and shrink big values with log(1 + x), keeping the sign."""
    X = np.nan_to_num(np.asarray(X, dtype=float))
    return np.sign(X) * np.log1p(np.abs(X))


def make_logreg(numeric):
    """Logistic regression: numeric features log-transformed, categories one-hot encoded, then all standardized."""
    prepare = ColumnTransformer(
        [
            ("num", FunctionTransformer(signed_log1p), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return make_pipeline(prepare, StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=3000))


def train_and_predict(matrix, X_test, numeric):
    """Train both models on all training rows and return 0/1 predictions for the test rows."""
    columns = numeric + CATEGORICAL
    X = matrix[columns]
    y = matrix["label"]

    # LightGBM gets the raw features. It handles missing values and categories by itself.
    lgbm = lgb.LGBMClassifier(**LGB_PARAMS)
    lgbm.fit(X, y)
    logreg = make_logreg(numeric)
    logreg.fit(X, y)

    # the predicted churn probability of each model; the ensemble is the mean of the two
    proba_lgbm = lgbm.predict_proba(X_test[columns])[:, 1]
    proba_logreg = logreg.predict_proba(X_test[columns])[:, 1]
    proba = (proba_lgbm + proba_logreg) / 2

    # Threshold = the churn rate of the training rows (about 5%). With 0.5 we would predict almost nobody,
    # and balanced accuracy counts the churners as much as all the others together.
    threshold = y.mean()
    return (proba >= threshold).astype(int)


# ---------------------------------------------------------------- 8. csv
def write_submission(ids, preds, no_events, name):
    """Write the Kaggle file with the columns id and target."""
    preds = preds.copy()
    preds[ids.isin(no_events).to_numpy()] = 0  # no logged-in event at all -> the user cannot cancel -> 0
    sub = pd.DataFrame({"id": ids, "target": preds})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT_DIR / name, index=False)
    print(f"{name}: {len(sub)} users, {sub['target'].mean():.1%} predicted as churn")


# ---------------------------------------------------------------- the pipeline
def main():
    """Run all steps and write the two submissions."""
    # 1. load
    ids = pd.read_csv(DATA_DIR / "example_submission.csv", dtype={"id": str})["id"]  # the users Kaggle scores
    train_events = load_events("train.parquet")
    test_events = load_events("test.parquet")

    # 2. blocks (before cleaning, because the jumps are found on all rows of the original file)
    starts = block_starts(train_events, test_events)
    print("a block starts at the rows", starts)

    # 3. clean
    train_events = clean_events(train_events)
    test_events = clean_events(test_events)
    blocks = pd.concat([user_blocks(train_events, starts), user_blocks(test_events, starts)])
    # One id of the template has only logged-out events (a bucket of 650k events, not a person).
    no_events = set(ids) - set(test_events["userId"].astype(str))

    # 4. labels
    snapshots = make_snapshots(train_events, TRAIN_CUTOFFS)
    print(f"{len(snapshots)} training rows, churn rate {snapshots['label'].mean():.1%}")

    # 5. features
    daily_train = daily_table(train_events)
    daily_test = daily_table(test_events)
    static_train = user_static(train_events)
    static_test = user_static(test_events)
    matrix = snapshot_matrix(daily_train, static_train, snapshots)
    X_test = build_features(daily_test, static_test, ids, TEST_CUTOFF)
    numeric = [col for col in X_test.columns if col not in CATEGORICAL]

    # 5b. + 6. - 8. the full-history model: the 21-day features plus the numbers over the whole history
    history_test = full_history_features(daily_test, static_test, ids, TEST_CUTOFF)
    history_columns = list(history_test.columns)
    matrix_history = add_full_history(matrix, daily_train, static_train)
    preds = train_and_predict(matrix_history, X_test.join(history_test), numeric + history_columns)
    write_submission(ids, preds, no_events, "submission_full_history.csv")

    # 6. - 8. the block model: the 21-day features plus three columns that say which block the user is in
    matrix = add_block_columns(matrix, matrix["userId"], blocks)
    X_test = add_block_columns(X_test, ids, blocks)
    print("churn rate of the training rows per block:")
    print(matrix.groupby(blocks.reindex(matrix["userId"]).to_numpy())["label"].mean().round(3).to_string())
    preds = train_and_predict(matrix, X_test, numeric + BLOCK_COLS)
    write_submission(ids, preds, no_events, "submission_block.csv")


if __name__ == "__main__":
    main()
