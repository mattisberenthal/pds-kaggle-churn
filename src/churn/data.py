"""Load the competition files, clean the event logs and find the source block of every user."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the project folder
DATA_DIR = ROOT / "data"

# The columns we use. firstName and lastName are personal data and ts is the same as time, so we never load them.
EVENT_COLS = ["userId", "auth", "page", "time", "sessionId", "level", "length", "registration", "userAgent", "gender"]
TEXT_COLS = ["userId", "auth", "page", "level", "userAgent", "gender"]
# Only these auth values belong to a real, logged-in user.
# "Cancelled" is the auth value of the churn event itself, so we have to keep it.
KEEP_AUTH = ["Logged In", "Cancelled"]
DROP_COLUMNS = ["firstName", "lastName", "ts"]


def load_events(name, data_dir=DATA_DIR):
    """Read train.parquet or test.parquet. One row is one event (a click) of one user."""
    # read_dictionary loads the text columns as categories, otherwise 17 million rows do not fit into memory
    events = pd.read_parquet(Path(data_dir) / name, columns=EVENT_COLS, read_dictionary=TEXT_COLS)
    # The files kept the row number each event had in the file they were cut from. We need it for the blocks.
    events["row"] = events.index
    return events.reset_index(drop=True)


def load_submission_template(data_dir=DATA_DIR):
    """Read example_submission.csv and keep only the ids. These are the users that Kaggle scores."""
    template = pd.read_csv(Path(data_dir) / "example_submission.csv", dtype={"id": str})
    return template.drop(columns="target")


def clean_events(events):
    """Keep only the events of logged-in users and drop the columns we never use.

    Logged Out, Guest, Login and Register events only exist in the test log. They would make page shares like
    Home look much bigger in test than in train.
    """
    keep = events["auth"].isin(KEEP_AUTH)
    return events[keep].drop(columns=DROP_COLUMNS, errors="ignore").reset_index(drop=True)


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
    """Return the block (0 to 3) of every user (index: userId as text). Every user has all events in one block."""
    block = events["row"] * 0
    for start in starts[1:]:
        block = block + (events["row"] >= start)  # one block further for every start we passed
    blocks = block.groupby(events["userId"], observed=True).first()
    blocks.index = blocks.index.astype(str)
    return blocks
