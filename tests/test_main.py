import pandas as pd

from churn.labels import CHURN_PAGE
from churn.main import main
from churn.submission import check_submission

START = pd.Timestamp("2018-10-01")
END = pd.Timestamp("2018-11-20")
CHURN_DAYS = ["10-24", "10-27", "10-30", "11-02", "11-05", "11-08", "11-12", "11-14", "11-16", "11-18"]
TEST_USERS = ["t0", "t1", "t2", "t3", "bucket"]


def daily_events(user, start, end, pages, auth="Logged In"):
    """One event per page and day at noon, from start up to (but not including) end."""
    rows = []
    for day in pd.date_range(start, end - pd.Timedelta(days=1), freq="D"):
        for i, page in enumerate(pages):
            rows.append(
                {
                    "userId": user,
                    "auth": auth,
                    "page": page,
                    "time": day + pd.Timedelta(hours=12, minutes=i),
                    "sessionId": 1,
                    "level": "free",
                    "length": 200.0 if page == "NextSong" else None,
                    "registration": pd.Timestamp("2018-09-01"),
                    "userAgent": "Mozilla/5.0 (Windows NT 6.1)",
                    "gender": "M",
                }
            )
    return rows


def write_fake_competition_files(folder):
    """Tiny stand-ins for the competition files: one source file of two blocks, cut into train and test."""
    # block 0: 30 train users who stay until the end, 2 test users and the bucket of logged-out events
    block_0 = []
    for u in range(30):
        block_0 += daily_events(f"s{u}", START, END, ["NextSong"])
    last_event = dict(block_0[0])
    last_event["time"] = END  # the log runs up to the cutoff itself
    block_0.append(last_event)
    for user in ["t0", "t1"]:
        block_0 += daily_events(user, START, END, ["NextSong"])
    block_0 += daily_events("bucket", START, END, ["Home"], auth="Logged Out")

    # block 1: 10 train users who churn (with Thumbs Down), spread over the whole period, and 2 test users
    block_1 = []
    for u, day in enumerate(CHURN_DAYS):
        churn_time = pd.Timestamp(f"2018-{day}")
        block_1 += daily_events(f"c{u}", START, churn_time, ["NextSong", "Thumbs Down"])
        for page in ["Cancel", CHURN_PAGE]:
            event = dict(block_1[-1])
            event["time"] = churn_time + pd.Timedelta(hours=12)
            event["page"] = page
            block_1.append(event)
    for user in ["t2", "t3"]:
        block_1 += daily_events(user, START, END, ["NextSong"])

    # like the real source file: every block sorted by time, one after the other, and a running row number
    block_0 = pd.DataFrame(block_0).sort_values("time", kind="stable")
    block_1 = pd.DataFrame(block_1).sort_values("time", kind="stable")
    source = pd.concat([block_0, block_1], ignore_index=True)
    in_test = source["userId"].isin(TEST_USERS)
    source[~in_test].to_parquet(folder / "train.parquet")
    source[in_test].to_parquet(folder / "test.parquet")
    pd.DataFrame({"id": TEST_USERS, "target": 0}).to_csv(folder / "example_submission.csv", index=False)


def test_main_writes_two_valid_submissions(tmp_path):
    write_fake_competition_files(tmp_path)

    paths = main(data_dir=tmp_path, out_dir=tmp_path / "out")

    assert [path.name for path in paths] == ["submission_full_history.csv", "submission_block.csv"]
    for path in paths:
        sub = pd.read_csv(path, dtype={"id": str})
        check_submission(sub, TEST_USERS)
        assert sub.set_index("id").loc["bucket", "target"] == 0  # no logged-in events -> always 0
