import pandas as pd

from churn.data import clean_events


def make_events() -> pd.DataFrame:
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
