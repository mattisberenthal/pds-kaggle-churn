import pandas as pd

from churn.data import EVENT_COLS, block_starts, clean_events, load_events, user_blocks


def make_events():
    return pd.DataFrame(
        {
            "userId": ["1", "1", "1", "", None, "2"],
            "auth": ["Logged In", "Logged In", "Cancelled", "Logged Out", "Guest", "Logged In"],
            "page": ["NextSong", "Cancel", "Cancellation Confirmation", "Home", "Home", "Home"],
            "firstName": ["A", "A", "A", None, None, "B"],
            "lastName": ["X", "X", "X", None, None, "Y"],
            "ts": [1, 2, 3, 4, 5, 6],
            "time": pd.to_datetime([1, 2, 3, 4, 5, 6], unit="ms"),
        }
    )


def test_drops_pii_and_duplicate_timestamp():
    cleaned = clean_events(make_events())
    assert not {"firstName", "lastName", "ts"} & set(cleaned.columns)


def test_keeps_only_attributable_logged_in_events():
    cleaned = clean_events(make_events())
    assert set(cleaned["auth"]) <= {"Logged In", "Cancelled"}
    assert cleaned["userId"].tolist() == ["1", "1", "1", "2"]


def test_keeps_cancellation_event_that_defines_the_label():
    # auth is "Cancelled" on the churn event: filtering to "Logged In" only would delete every label
    cleaned = clean_events(make_events())
    assert (cleaned["page"] == "Cancellation Confirmation").sum() == 1


def test_works_on_categorical_columns():
    # load_events returns string columns as categoricals
    events = make_events().astype({"userId": "category", "auth": "category", "page": "category"})
    assert len(clean_events(events)) == 4


def test_load_events_keeps_the_row_number_of_the_source_file(tmp_path):
    events = pd.DataFrame({col: ["x", "y"] for col in EVENT_COLS}, index=[7, 9])
    events["firstName"] = "A"  # personal data: must not be loaded
    events.to_parquet(tmp_path / "train.parquet")

    loaded = load_events("train.parquet", tmp_path)

    assert list(loaded["row"]) == [7, 9]
    assert list(loaded.columns) == EVENT_COLS + ["row"]


# The source file: block 0 (rows 0-3, users a and t), then block 1 (rows 4-6, users b and u), each sorted by time.
# The users a and b went to the train file, t and u to the test file.
def day(d):
    return pd.Timestamp("2018-10-01") + pd.Timedelta(days=d)


TRAIN = pd.DataFrame({"userId": ["a", "a", "b", "b"], "row": [0, 2, 4, 6], "time": [day(0), day(5), day(1), day(8)]})
TEST = pd.DataFrame({"userId": ["t", "t", "u"], "row": [1, 3, 5], "time": [day(2), day(9), day(3)]})


def test_a_block_starts_where_the_time_jumps_back():
    assert block_starts(TRAIN, TEST) == [0, 4]


def test_every_user_gets_the_block_of_the_rows():
    starts = block_starts(TRAIN, TEST)
    assert user_blocks(TRAIN, starts).to_dict() == {"a": 0, "b": 1}
    assert user_blocks(TEST, starts).to_dict() == {"t": 0, "u": 1}
