"""Load the competition files and clean the event logs."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]  # the project folder
DATA_DIR = ROOT / "data"

# Only these auth values belong to a real, logged-in user.
# "Cancelled" is the auth value of the churn event itself, so we have to keep it.
KEEP_AUTH = ["Logged In", "Cancelled"]
# firstName and lastName are personal data, ts is the same as time.
DROP_COLUMNS = ["firstName", "lastName", "ts"]


def load_events(name, data_dir=DATA_DIR, columns=None):
    """Read train.parquet or test.parquet. Text columns are loaded as categories to save memory."""
    path = Path(data_dir) / name
    text_columns = []
    for field in pq.read_schema(path):
        if field.type == pa.string() and (columns is None or field.name in columns):
            text_columns.append(field.name)
    table = pq.read_table(path, columns=columns, read_dictionary=text_columns)
    return table.to_pandas()


def load_submission_template(data_dir=DATA_DIR):
    """Read example_submission.csv. Its ids are the users that Kaggle scores."""
    return pd.read_csv(Path(data_dir) / "example_submission.csv", dtype={"id": str})


def clean_events(events):
    """Keep only the events of logged-in users and drop the columns we never use.

    Logged Out, Guest, Login and Register events only exist in the test log. They would make page shares like
    Home look much bigger in test than in train.
    """
    keep = events["auth"].isin(KEEP_AUTH) & events["userId"].notna() & (events["userId"] != "")
    drop = [col for col in DROP_COLUMNS if col in events.columns]
    return events[keep].drop(columns=drop).reset_index(drop=True)
