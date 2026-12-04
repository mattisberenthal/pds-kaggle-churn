"""EDA of the event logs.

The data is a click log of a music service: one row is one event of one user. There is no target column,
churn is the page "Cancellation Confirmation". Two levels:

  A. event level  quality, time coverage, how train and test are split, where the churn event appears
  B. user level   one row per user with simple features -> signal, correlation, train/test shift

The label here is "the user has a churn event at any time". It is only for exploration.

Output visible in drive/outputs/eda/.

    uv run python eda/eda.py              # full run
    uv run python eda/eda.py --users 500  # smoke test on 500 users per set
"""

import argparse
import re
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from churn.data import DATA_DIR, ROOT, load_events

warnings.simplefilter("ignore")  # keep the console short, the results go to report.md
SEED = 42
START = time.perf_counter()

CHURN_PAGES = ["Cancellation Confirmation"]
LEAK_PAGES = ["Cancel", "Cancellation Confirmation"]  # these are the churn itself, so never features
PII_COLS = ["firstName", "lastName"]
EXCLUDE = ["first", "last", "days_to_end"]  # timing columns that give away the label
PLATFORMS = {"iOS": "iPhone|iPad", "Android": "Android", "Windows": "Windows", "Mac": "Macintosh", "Linux": "Linux"}

# Same colors in all charts: blue = retained, orange = churned, violet = train, green = test.
C_NEG, C_POS = "#257de0", "#f47230"
C_TRAIN, C_TEST = "#6a4ce2", "#00b894"
C_GRAY = "#666666"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#ec4647"])

plt.rcParams.update(
    {
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def log(msg):
    print(f"[{time.perf_counter() - START:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------- report
def fmt(v, floatfmt="{:.3f}"):
    """One table cell as text."""
    if pd.isna(v):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return floatfmt.format(v)
    return str(v).replace("|", "/").replace("\n", " ")


def add_heading(lines, text, level=2):
    lines.extend(["#" * level + " " + text, ""])


def add_text(lines, text):
    lines.extend([text, ""])


def add_why(lines, text):
    """One line that says why this section matters."""
    lines.extend([f"> *Why:* {text}", ""])


def add_table(lines, df, max_rows=30, floatfmt="{:.3f}"):
    """Add a table in markdown: the index is the first column."""
    df = df.head(max_rows)
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines.extend(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
    for idx, row in zip(df.index, df.itertuples(index=False)):
        cells = [fmt(idx)] + [fmt(v, floatfmt) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")


def add_figure(lines, fig, out, name):
    """Save a figure to out/figures/ and show it in the report."""
    path = out / "figures" / f"{slug(name)}.png"
    fig.savefig(path)
    plt.close(fig)
    lines.extend([f"![]({path.relative_to(out).as_posix()})", ""])


def slug(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s))[:60]


# ------------------------------------------------------------------- data helpers
def users_of(events, pages=None):
    """The set of user ids, optionally only the users with an event on one of the pages."""
    users = events["userId"]
    if pages is not None:
        users = users[events["page"].isin(pages)]
    return {str(u) for u in users.dropna().unique()} - {""}


def sample_users(events, n):
    users = pd.Series(sorted(users_of(events)))
    keep = set(users.sample(min(n, len(users)), random_state=SEED))
    return events[events["userId"].astype("string").isin(keep)].copy()


def share(s):
    """Percent of rows per value."""
    counts = s.value_counts(normalize=True) * 100
    counts.index = counts.index.astype(str)
    return counts


def days(timedelta):
    return timedelta.dt.total_seconds() / 86400


def user_table(events):
    """One row per user with simple features. Only for the EDA, the model features are in src/churn/features.py."""
    uid = events["userId"]
    cols = ["userId", "sessionId", "page", "time", "registration", "length", "artist",
            "level", "gender", "location", "userAgent"]
    e = events.loc[uid.notna() & (uid != "") & ~events["page"].isin(LEAK_PAGES), cols].reset_index(drop=True)
    e["userId"] = e["userId"].astype("category").cat.remove_unused_categories()
    key = e["userId"]
    g = e.groupby("userId", observed=True)
    first, last = g["time"].min(), g["time"].max()
    t = pd.DataFrame({
        "first": first,
        "last": last,
        "n_events": g.size(),
        "n_sessions": g["sessionId"].nunique(),
        "active_days": e["time"].dt.floor("D").groupby(key, observed=True).nunique(),
        "span_days": days(last - first),
        "tenure_days": days(last - g["registration"].min()),
        "n_songs": (e["page"] == "NextSong").groupby(key, observed=True).sum(),
        "listen_hours": g["length"].sum() / 3600,
        "n_artists": g["artist"].nunique(),
        "level_changed": (g["level"].nunique() > 1).astype(int),
    })
    t["events_per_active_day"] = t["n_events"] / t["active_days"]
    t["songs_per_session"] = t["n_songs"] / t["n_sessions"]
    t["active_day_ratio"] = t["active_days"] / np.floor(t["span_days"] + 1)
    t["artist_diversity"] = t["n_artists"] / t["n_songs"].where(t["n_songs"] > 0)

    # share of every page among the events of the user
    page_counts = e.groupby(["userId", "page"], observed=True).size().unstack(fill_value=0)
    page_counts.columns = [f"share_{slug(c)}" for c in page_counts.columns]
    t = t.join(page_counts.div(page_counts.sum(axis=1), axis=0))

    # the level of the last event
    last_idx = g["time"].idxmax()
    t["level_last"] = pd.Series(e.loc[last_idx.to_numpy(), "level"].astype(str).to_numpy(), index=last_idx.index)

    t["gender"] = g["gender"].first().astype("string").fillna("NA")
    location = g["location"].first().astype("string").fillna("NA")
    t["state"] = location.str.split(", ").str[-1].str[:2]
    user_agent = g["userAgent"].first().astype("string").fillna("NA")
    t["platform"] = "other"
    for name in reversed(list(PLATFORMS)):  # reversed, so that the first match in PLATFORMS wins
        t.loc[user_agent.str.contains(PLATFORMS[name]), "platform"] = name

    t.index = t.index.astype(str)
    t.index.name = "userId"
    return t.replace([np.inf, -np.inf], np.nan)


def auc(y, x):
    """AUC of one numeric feature alone, NaN if there is too little to compute it."""
    ok = x.notna()
    if ok.sum() < 30 or y[ok].nunique() < 2 or x[ok].nunique() < 2:
        return np.nan
    return roc_auc_score(y[ok], x[ok].astype(float))


def target_encoding_auc(x, y, folds=5, smooth=20):
    """AUC of a categorical feature: every level is replaced by its smoothed churn rate from the other folds."""
    x = x.astype("string").fillna("__NA__")
    if x.nunique() < 2:
        return np.nan
    y = y.to_numpy()
    prior = y.mean()
    encoded = np.empty(len(x))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    for fit_idx, val_idx in splitter.split(np.zeros(len(y)), y):
        fit = pd.DataFrame({"x": x.iloc[fit_idx].to_numpy(), "y": y[fit_idx]})
        stats = fit.groupby("x")["y"].agg(["sum", "count"])
        rate = (stats["sum"] + prior * smooth) / (stats["count"] + smooth)
        encoded[val_idx] = x.iloc[val_idx].map(rate).astype("float64").fillna(prior).to_numpy()
    return roc_auc_score(y, encoded)


def psi(p, q):
    """Population stability index of two lists of shares."""
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return np.sum((p - q) * np.log(p / q))


def psi_numeric(a, b, bins=10):
    """PSI of a numeric feature, with the bins at the deciles of a."""
    a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(edges) < 1:
        return np.nan
    k = len(edges) + 1
    p = np.bincount(np.searchsorted(edges, a, side="right"), minlength=k) / len(a)
    q = np.bincount(np.searchsorted(edges, b, side="right"), minlength=k) / len(b)
    return psi(p, q)


def psi_categorical(a, b, top=30):
    a, b = a.astype("string").fillna("NA"), b.astype("string").fillna("NA")
    levels = a.value_counts().index[:top]
    p = a.where(a.isin(levels), "__other__").value_counts(normalize=True)
    q = b.where(b.isin(levels), "__other__").value_counts(normalize=True)
    idx = p.index.union(q.index)
    return psi(p.reindex(idx, fill_value=0).to_numpy(), q.reindex(idx, fill_value=0).to_numpy())


def adversarial(train, test, num, cat, folds=5):
    """Train a model to tell train users from test users. AUC 0.5 = same distribution.

    Returns the AUC and the mean gain of every feature.
    """
    cols = num + cat
    X = pd.concat([train[cols], test[cols]], ignore_index=True)
    is_test = np.r_[np.zeros(len(train), int), np.ones(len(test), int)]
    for c in cat:
        X[c] = X[c].astype("string").astype("category")
    X.columns = [f"f{i}" for i in range(len(cols))]
    proba, gain = np.zeros(len(X)), np.zeros(len(cols))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    for fit_idx, val_idx in splitter.split(X, is_test):
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
        model.fit(X.iloc[fit_idx], is_test[fit_idx])
        proba[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
        gain += model.booster_.feature_importance(importance_type="gain")
    return roc_auc_score(is_test, proba), pd.Series(gain / folds, index=cols)


def rate_table(x, y, max_levels=15):
    """Churn rate and number of users per level; the rare levels are put together into "other"."""
    x = x.astype("string").fillna("NA")
    g = y.groupby(x).agg(rate="mean", n="size").sort_values("n", ascending=False)
    g.index = g.index.astype(str)
    if len(g) > max_levels:
        rest, g = g.iloc[max_levels:], g.iloc[:max_levels].copy()
        g.loc[f"other ({len(rest)} levels)"] = [(rest["rate"] * rest["n"]).sum() / rest["n"].sum(), rest["n"].sum()]
    return g


# ------------------------------------------------------------------- plots
def plot_hbar(values, title, xlabel, left=0.0, top=25):
    s = values.dropna().head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1.4))
    ax.barh([str(i)[:40] for i in s.index], s.to_numpy() - left, left=left, color=C_NEG, height=0.68)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    return fig


def plot_daily(train_time, test_time):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for s, color, label in [(train_time, C_TRAIN, "train"), (test_time, C_TEST, "test")]:
        per_day = s.dt.floor("D").value_counts().sort_index()
        ax.plot(per_day.index, per_day.to_numpy(), color=color, label=label)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Events per day")
    ax.legend()
    return fig


def plot_target(n_neg, n_pos):
    values, total = [n_neg, n_pos], n_neg + n_pos
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bars = ax.bar(["retained", "churned"], values, color=[C_NEG, C_POS], width=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n{v / total:.1%}", ha="center", va="bottom")
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_title("Train users by label")
    ax.grid(axis="x", visible=False)
    return fig


def plot_lift(lift):
    s = lift.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0].sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1.6))
    colors = [C_POS if v >= 1 else C_NEG for v in s]
    ax.barh([str(i)[:36] for i in s.index], s.to_numpy() - 1, left=1, height=0.68, color=colors)
    ax.axvline(1, color=C_GRAY, lw=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xlabel("mean page share, churned / retained (log scale)")
    ax.set_title("What churners do differently")
    ax.legend(handles=[Patch(color=C_POS, label="more frequent among churners"),
                       Patch(color=C_NEG, label="less frequent among churners")], loc="lower right")
    ax.grid(axis="y", visible=False)
    return fig


def plot_numeric(x, y, name, overall):
    """Left: distribution per class. Right: churn rate per decile. Returns None if the feature is constant."""
    ok = x.notna()
    x, y = x[ok].astype(float), y[ok]
    lo, hi = x.quantile([0.005, 0.995])
    if hi <= lo:
        return None
    keep = (x >= lo) & (x <= hi)
    bins = np.linspace(lo, hi, 40)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    for cls, color, label in [(0, C_NEG, "retained"), (1, C_POS, "churned")]:
        left.hist(x[keep & (y == cls)], bins=bins, density=True, histtype="step", lw=2, color=color, label=label)
    left.set_title(f"{name}: distribution by class")
    left.set_ylabel("density")
    left.legend()
    decile = pd.qcut(x, 10, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y}).groupby(decile, observed=True).agg(x=("x", "median"), rate=("y", "mean"))
    right.plot(g["x"], g["rate"], marker="o", color=C_POS)
    right.axhline(overall, color=C_GRAY, ls="--", lw=1)
    right.text(right.get_xlim()[0], overall, " overall", color=C_GRAY, va="bottom")
    right.yaxis.set_major_formatter(PercentFormatter(1.0))
    right.set_title(f"{name}: churn rate by decile")
    right.set_xlabel(f"{name} (decile median)")
    return fig


def plot_rate_by_level(g, title, overall):
    g = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(g) + 1.3))
    ax.barh([str(i)[:32] for i in g.index], g["rate"], color=C_POS, height=0.68)
    xmax = max(g["rate"].max(), overall)
    ax.axvline(overall, color=C_GRAY, ls="--", lw=1)
    ax.text(overall, len(g) - 0.4, f" overall {overall:.1%}", color=C_GRAY, va="bottom")
    for i, (rate, n) in enumerate(zip(g["rate"], g["n"])):
        ax.text(rate + xmax * 0.01, i, f"{rate:.1%} · n={int(n):,}", va="center", color=C_GRAY)
    ax.set_xlim(0, xmax * 1.4)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(title)
    ax.set_xlabel("churn rate")
    ax.grid(axis="y", visible=False)
    return fig


def plot_corr(corr):
    n = len(corr)
    labels = [str(c)[:24] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(0.32 * n + 3, 0.32 * n + 2.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90)
    ax.set_yticks(range(n), labels)
    ax.grid(False)
    ax.set_title("Spearman correlation of user features")
    fig.colorbar(im, ax=ax, fraction=0.04, label="ρ")
    return fig


# ------------------------------------------------------------------- sections of the report
def section_overview(train, test, sub, users_train, users_test, flags):
    """Sizes, time ranges and how the submission ids match the users. Returns the overview table."""
    sub_ids = set(sub["id"].astype(str))
    in_test = len(sub_ids & users_test) / len(sub_ids)
    in_train = len(sub_ids & users_train) / len(sub_ids)
    overview = pd.DataFrame({"value": {
        "train events": len(train),
        "test events": len(test),
        "train users": len(users_train),
        "test users": len(users_test),
        "users in both": len(users_train & users_test),
        "train time": f"{train['time'].min()} -> {train['time'].max()}",
        "test time": f"{test['time'].min()} -> {test['time'].max()}",
        "train memory (MB)": round(train.memory_usage(deep=True).sum() / 2**20, 1),
        "submission rows": len(sub),
        "submission columns": ", ".join(sub.columns),
        "submission `id` found in test userIds": f"{in_test:.1%}",
        "submission `id` found in train userIds": f"{in_train:.1%}",
        "original row index train/test": f"{train.index.min():,}-{train.index.max():,} / "
                                         f"{test.index.min():,}-{test.index.max():,}",
    }})
    overview.index.name = "item"

    if in_test > 0.99:
        flags.append(("submission `id` = test userId (one row per test user)",
                      "prediction unit is the USER, not the event -> aggregate events into a user table"))
    if len(users_train) < 50_000:
        flags.append((f"only {len(users_train):,} train users (= rows at the prediction unit)",
                      "small data: CV variance is high -> repeated stratified K-fold, simple/regularized models, "
                      "little tuning"))
    flags.append((f"personal data present: {PII_COLS}", "drop immediately, never use as features"))
    return overview


def section_quality(train, test, lines, flags):
    """A1: missing values, events without a user, duplicates."""
    add_heading(lines, "A1. Event-level data quality")
    add_why(lines, "Separates structural gaps (songs only exist on NextSong events) from real data problems.")
    missing = pd.DataFrame({"missing_train_%": train.isna().mean() * 100, "missing_test_%": test.isna().mean() * 100})
    missing.index.name = "column"
    add_table(lines, missing.sort_values("missing_train_%", ascending=False), floatfmt="{:.2f}")

    is_song = train["page"] == "NextSong"
    add_text(lines, f"Missing `song` - on NextSong events: **{train.loc[is_song, 'song'].isna().mean():.2%}**, "
                    f"on all other events: **{train.loc[~is_song, 'song'].isna().mean():.2%}** "
                    "(structural if ~0% / ~100%)")

    no_user = train["userId"].isna() | (train["userId"] == "")
    auth_no_user = train.loc[no_user, "auth"].value_counts(normalize=True).head(4)
    add_text(lines, f"Events without userId: **{no_user.mean():.2%}** · their auth: "
                    + ", ".join(f"{k} {v:.0%}" for k, v in auth_no_user.items() if v > 0))
    if no_user.any():
        flags.append((f"{no_user.mean():.1%} of events have no userId (logged out / guest)",
                      "cannot be attributed to a user -> excluded from user features"))

    n_dup = int(pd.util.hash_pandas_object(train, index=False).duplicated().sum())
    add_text(lines, f"Fully duplicated events (train): **{n_dup:,}**")
    if n_dup:
        flags.append((f"{n_dup:,} duplicated events in train",
                      "deduplicate before aggregating, else counts are inflated"))

    # is ts the same as time, only in milliseconds?
    sample = train[["ts", "time"]].dropna().head(100_000)
    time_ms = (sample["time"] - pd.Timestamp(0)).dt.total_seconds() * 1000
    if np.isclose(time_ms.to_numpy(), sample["ts"].to_numpy(dtype=float), atol=1).mean() > 0.99:
        flags.append(("`ts` is the same information as `time`", "drop `ts`"))


def section_split(train, test, users_train, users_test, lines, flags, out):
    """A2: events per day and whether train and test share users."""
    add_heading(lines, "A2. Time coverage & how train/test are split")
    add_why(lines, "The split mechanism (by user or by time) dictates the validation scheme. "
                   "CV must reproduce it, otherwise the CV score is fiction.")
    add_figure(lines, plot_daily(train["time"], test["time"]), out, "A2_events_per_day")
    both = users_train & users_test
    add_text(lines, f"Users in both sets: **{len(both):,}**")
    if not both:
        flags.append(("no user appears in both train and test (split by user)",
                      "GroupKFold/StratifiedKFold over USERS; never let one user's events land in two folds"))


def section_label(train, test, users_train, lines, flags, out):
    """A3: where the churn event appears. Returns the user tables of train and test and the label of the train users."""
    add_heading(lines, "A3. Label diagnostics (what is churn?)")
    add_why(lines, "No target column exists: the label is a definition. Check where the churn event appears "
                   "and whether test logs contain it - this is the core leakage question.")
    pages = pd.DataFrame({"train_%": share(train["page"]), "test_%": share(test["page"])}).fillna(0)
    pages.index.name = "page"
    pages = pages.sort_values("train_%", ascending=False)
    pages.to_csv(out / "tables" / "pages.csv")
    add_table(lines, pages, max_rows=40)
    auth = pd.DataFrame({"train_%": share(train["auth"]), "test_%": share(test["auth"])}).fillna(0)
    auth.index.name = "auth"
    add_table(lines, auth)

    churned_train, churned_test = users_of(train, CHURN_PAGES), users_of(test, CHURN_PAGES)
    add_text(lines, f"Users with {CHURN_PAGES}: train **{len(churned_train):,}** "
                    f"({len(churned_train) / len(users_train):.1%}) · test **{len(churned_test):,}**")
    if not churned_test:
        flags.append(("test logs contain no churn events, train logs do",
                      "test history ends BEFORE churn -> build train features only from events before a cutoff "
                      "(simulate the test situation); otherwise the Cancel funnel and the cut history leak the "
                      "label"))

    log("building user tables")
    ut_train, ut_test = user_table(train), user_table(test)
    ut_train["days_to_end"] = days(train["time"].max() - ut_train["last"])
    ut_test["days_to_end"] = days(test["time"].max() - ut_test["last"])
    y = pd.Series(ut_train.index.isin(churned_train).astype(int), index=ut_train.index, name="churn")
    pd.concat([ut_train, y], axis=1).to_csv(out / "tables" / "user_table_train.csv")

    window_cols = ["days_to_end", "span_days", "active_days", "n_events"]
    window = pd.DataFrame({
        "train retained": ut_train.loc[y == 0, window_cols].median(),
        "train churned": ut_train.loc[y == 1, window_cols].median(),
        "test users": ut_test[window_cols].median(),
    })
    window.index.name = "median per user"
    add_text(lines, "Observation window per group (medians) - compare which train group the test users resemble:")
    add_table(lines, window, floatfmt="{:.1f}")
    if window.loc["days_to_end", "train churned"] > window.loc["days_to_end", "train retained"] + 3:
        flags.append(("churned users' history stops at cancellation, retained users' runs to the end",
                      "recency and raw volume counts encode the label by construction -> fixed observation window, "
                      "rates instead of counts"))
    return ut_train, ut_test, y


def section_signal(ut_train, y, num, cat, lines, flags, out):
    """B1: what every feature predicts alone. Returns the ranking table (index: feature, best first)."""
    add_heading(lines, "B1. User level: label & univariate signal")
    add_why(lines, "Ranks the user features by what each one predicts alone (AUC, 0.5 = nothing). "
                   "An AUC near 1.0 points to leakage.")
    add_figure(lines, plot_target(int((y == 0).sum()), int(y.sum())), out, "B1_label")
    overall = y.mean()
    if overall < 0.2 or overall > 0.8:
        flags.append((f"imbalanced label ({overall:.1%} churned users)",
                      "stratified folds; judge by the competition metric (+ PR-AUC), never accuracy"))

    rows = []
    for c in ut_train.columns:
        if c in EXCLUDE:
            continue
        x = ut_train[c]
        direction = "n/a"
        if c in cat:
            kind, a = "categorical", target_encoding_auc(x, y)
        else:
            kind, a = "numeric", auc(y, x)
            if not np.isnan(a):
                direction = "higher -> more churn" if a >= 0.5 else "higher -> less churn"
                a = max(a, 1 - a)
        rows.append({"feature": c, "type": kind, "auc": a, "direction": direction,
                     "missing_%": x.isna().mean() * 100, "n_unique": int(x.nunique())})
    sig = pd.DataFrame(rows).set_index("feature").sort_values("auc", ascending=False)
    sig.to_csv(out / "tables" / "signal_ranking.csv")

    labels = [f"{name} [{kind[:3]}]" for name, kind in zip(sig.index, sig["type"])]
    fig = plot_hbar(pd.Series(sig["auc"].to_numpy(), index=labels), "Univariate signal of user features (top 25)",
                    "AUC (0.5 = no signal)", left=0.5)
    add_figure(lines, fig, out, "B1_signal_ranking")
    add_table(lines, sig, max_rows=40)
    leak = sig.index[sig["auc"] >= 0.9].tolist()
    if leak:
        flags.append((f"single features with AUC >= 0.9: {leak}",
                      "almost certainly window/label leakage -> recompute in a fixed pre-cutoff window and re-check"))

    # page shares of churned users divided by the page shares of retained users
    share_cols = [c for c in num if c.startswith("share_")]
    lift = pd.DataFrame({"retained_%": ut_train.loc[y == 0, share_cols].mean() * 100,
                         "churned_%": ut_train.loc[y == 1, share_cols].mean() * 100})
    lift["lift"] = lift["churned_%"] / lift["retained_%"].replace(0, np.nan)
    lift.index = [c.removeprefix("share_") for c in lift.index]
    lift.index.name = "page"
    lift = lift.sort_values("lift", ascending=False)
    add_figure(lines, plot_lift(lift["lift"]), out, "B1_page_lift")
    add_table(lines, lift, max_rows=40)
    return sig


def section_numeric(ut_train, y, num, sig, top, lines, flags, out):
    """B2: distribution of the numeric features and churn rate per decile."""
    add_heading(lines, "B2. Numeric user features")
    add_why(lines, "Skew/outliers decide transforms for linear models; decile curves show monotone vs. "
                   "non-linear effects.")
    X = ut_train[num].astype("float64")
    profile = X.describe(percentiles=[0.01, 0.5, 0.99]).T
    profile["skew"] = X.skew()
    profile["zeros_%"] = (X == 0).mean() * 100
    profile = profile.loc[[c for c in sig.index if c in num]]
    profile.index.name = "feature"
    profile.to_csv(out / "tables" / "numeric_profile.csv")
    add_table(lines, profile[["mean", "std", "min", "1%", "50%", "99%", "max", "skew", "zeros_%"]],
              max_rows=40, floatfmt="{:.3g}")
    skewed = profile.index[profile["skew"].abs() > 2].tolist()
    if skewed:
        flags.append((f"{len(skewed)} heavily skewed user features (|skew| > 2)",
                      "log/rank transform for linear models; irrelevant for tree models"))

    many_values = [c for c in sig.index if c in num and sig.loc[c, "n_unique"] > 10]
    for c in many_values[:top]:
        fig = plot_numeric(ut_train[c], y, c, y.mean())
        if fig is not None:
            add_figure(lines, fig, out, f"B2_num_{c}")


def section_categorical(ut_train, y, cat, sig, top, lines, out):
    """B3: churn rate per level of the categorical features and of the numeric ones with few values."""
    add_heading(lines, "B3. Categorical user features")
    add_why(lines, "Churn rate per segment (subscription level, platform, region).")
    few_values = [c for c in sig.index if c in cat or sig.loc[c, "n_unique"] <= 10]
    for c in few_values[:top]:
        fig = plot_rate_by_level(rate_table(ut_train[c], y), f"{c}: churn rate by level", y.mean())
        add_figure(lines, fig, out, f"B3_cat_{c}")


def section_correlation(ut_train, num, sig, lines, flags, out):
    """B4: Spearman correlation between the numeric features."""
    add_heading(lines, "B4. Correlation of user features (Spearman)")
    add_why(lines, "Redundant features blur coefficients and importances; they hardly hurt tree models.")
    corr = ut_train[num].astype("float64").corr(method="spearman")
    corr.to_csv(out / "tables" / "correlation_spearman.csv")
    order = [c for c in sig.index if c in num][:30]
    add_figure(lines, plot_corr(corr.loc[order, order]), out, "B4_correlation")

    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)  # every pair once
    pairs = corr.where(upper).stack().dropna().rename("rho").to_frame()
    pairs["abs"] = pairs["rho"].abs()
    pairs = pairs.sort_values("abs", ascending=False)
    top_pairs = pairs.head(15)[["rho"]].copy()
    top_pairs.index = [f"{a} ~ {b}" for a, b in top_pairs.index]
    top_pairs.index.name = "pair"
    add_table(lines, top_pairs)
    n_high = int((pairs["abs"] >= 0.9).sum())
    if n_high:
        flags.append((f"{n_high} user-feature pairs with |rho| >= 0.9",
                      "keep one per pair for linear models and importance plots; justify the choice"))


def section_shift(ut_train, ut_test, num, cat, lines, flags, out):
    """B5: how the train users differ from the test users."""
    add_heading(lines, "B5. Train vs. test users (shift)")
    add_why(lines, "If a model can tell train users from test users, CV overstates the leaderboard. With truncated "
                   "test logs, volume/window features should be the separators - that confirms the cutoff "
                   "hypothesis.")
    common = [c for c in num + cat if c in ut_test.columns]
    rows = []
    for c in num + cat:
        a = ut_train[c]
        b = ut_test[c] if c in common else pd.Series(dtype=float)
        if c in num:
            a, b = a.dropna().astype(float), b.dropna().astype(float)
            ks = ks_2samp(a, b).statistic if len(a) > 1 and len(b) > 1 else np.nan
            rows.append({"feature": c, "ks": ks, "psi": psi_numeric(a, b)})
        else:
            rows.append({"feature": c, "ks": np.nan, "psi": psi_categorical(a, b)})
    shift = pd.DataFrame(rows).set_index("feature")

    adv_auc, gain = adversarial(ut_train, ut_test, [c for c in num if c in common], [c for c in cat if c in common])
    shift["adv_gain_%"] = (gain / gain.sum() * 100).reindex(shift.index)
    shift = shift.sort_values("adv_gain_%", ascending=False)
    fig = plot_hbar(shift["adv_gain_%"], f"What separates train from test users (AUC {adv_auc:.3f})",
                    "share of adversarial gain (%)", top=20)
    add_figure(lines, fig, out, "B5_adversarial_importance")
    shift.to_csv(out / "tables" / "shift.csv")
    add_text(lines, f"Adversarial AUC (LightGBM, 5-fold): **{adv_auc:.3f}** (0.5 = indistinguishable) · "
                    "PSI: <0.1 stable, 0.1-0.25 moderate, >0.25 major")
    add_table(lines, shift, max_rows=20)
    if adv_auc > 0.6:
        flags.append((f"train and test users differ (adversarial AUC {adv_auc:.3f}); "
                      f"drivers: {shift.index[:5].tolist()}",
                      "CV on naive features will be optimistic -> align feature windows with the test situation"))


# ------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description="EDA of the event logs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "drive" / "outputs" / "eda")
    parser.add_argument("--users", type=int, help="keep only N random users per set (smoke test)")
    parser.add_argument("--top", type=int, default=12, help="features per type to plot")
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    lines = []  # the lines of the sections A1 to B5
    flags = []  # the findings as (finding, implication)

    log("loading events")
    train = load_events("train.parquet", args.data_dir)
    test = load_events("test.parquet", args.data_dir)
    sub = pd.read_csv(args.data_dir / "example_submission.csv")
    if args.users:
        train, test = sample_users(train, args.users), sample_users(test, args.users)
    log(f"train events {train.shape}, test events {test.shape}")
    users_train, users_test = users_of(train), users_of(test)

    overview = section_overview(train, test, sub, users_train, users_test, flags)
    log("A1 event-level quality")
    section_quality(train, test, lines, flags)
    log("A2 time coverage and split structure")
    section_split(train, test, users_train, users_test, lines, flags, out)
    log("A3 label diagnostics")
    ut_train, ut_test, y = section_label(train, test, users_train, lines, flags, out)

    cat = [c for c in ut_train.columns if c not in EXCLUDE and not pd.api.types.is_numeric_dtype(ut_train[c])]
    num = [c for c in ut_train.columns if c not in EXCLUDE and c not in cat]
    log("B1 user-level signal")
    sig = section_signal(ut_train, y, num, cat, lines, flags, out)
    log("B2 numeric user features")
    section_numeric(ut_train, y, num, sig, args.top, lines, flags, out)
    log("B3 categorical user features")
    section_categorical(ut_train, y, cat, sig, args.top, lines, out)
    log("B4 correlation")
    section_correlation(ut_train, num, sig, lines, flags, out)
    log("B5 train/test shift (adversarial validation)")
    section_shift(ut_train, ut_test, num, cat, lines, flags, out)

    # the report starts with the overview and the findings, then the sections follow
    top = []
    add_heading(top, "EDA report - churn-prediction-26-27", 1)
    add_text(top, f"Generated {time.strftime('%Y-%m-%d %H:%M')} · label: user has {CHURN_PAGES}"
                  + (f" · **SMOKE TEST ({args.users} users per set)**" if args.users else ""))
    add_heading(top, "0. Overview")
    add_table(top, overview)
    add_heading(top, "Findings -> implications")
    add_why(top, "Links the EDA to the modeling decisions.")
    add_table(top, pd.DataFrame(flags, columns=["finding", "implication"]).set_index("finding"), max_rows=100)
    (out / "report.md").write_text("\n".join(top + lines), encoding="utf-8")

    log("done")
    print("\nFINDINGS -> IMPLICATIONS")
    for finding, implication in flags:
        print(f" - {finding}\n     -> {implication}")
    print(f"\nreport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
