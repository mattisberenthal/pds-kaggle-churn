"""
Phase 1 - EDA for Kaggle `churn-prediction-26-27`  (event log -> user-level churn).

The data is a clickstream of a music service (one row = one event of one user),
not a customer table, and it has NO target column: churn must be DEFINED from the
events, and the prediction unit is (presumably) the user. Two levels:

  A. event level  quality, time coverage, how train/test are split, label diagnostics
  B. user level   provisional user features + provisional label -> signal, shift, correlation

Provisional label: a user churned if they have an event in CHURN_PAGES (Sparkify
convention). Verify against the competition's Data/Evaluation text before modeling.

Output (drive/outputs/eda/): report.md (open in Obsidian), figures/*.png, tables/*.csv
Reads data/*.parquet if extracted, otherwise straight from data/churn-prediction-26-27.zip.

    python eda/eda.py              # full run
    python eda/eda.py --users 500  # smoke test on 500 users per set
"""
from __future__ import annotations

import argparse
import io
import re
import time
import warnings
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.simplefilter("ignore")  # keep console compact; results go to report.md
SEED = 42
ROOT = Path(__file__).resolve().parents[1]  # repo root
T0 = time.perf_counter()

# --- label definition (assumption - verify against the competition description) ---
CHURN_PAGES = ["Cancellation Confirmation"]
LEAK_PAGES = ["Cancel", "Cancellation Confirmation"]  # define/precede the label -> never features
PII_COLS = ["firstName", "lastName"]
EXCLUDE = {"first", "last", "days_to_end"}  # timing columns that encode the label by construction
PLATFORMS = {"iOS": "iPhone|iPad", "Android": "Android", "Windows": "Windows", "Mac": "Macintosh", "Linux": "Linux"}

# Colors follow the entity across all charts: blue = retained, orange = churned,
# violet = train, aqua = test (CVD-validated). Diverging blue <-> gray <-> red.
C_NEG, C_POS = "#257de0", "#f47230"
C_TRAIN, C_TEST = "#6a4ce2", "#00b894"
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e5e5e5"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#ec4647"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": C_TEXT2, "axes.labelcolor": C_TEXT, "text.color": C_TEXT,
    "xtick.color": C_TEXT2, "ytick.color": C_TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})


# ----------------------------------------------------------------------------- io
def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


class Source:
    """Reads a file from data_dir if present, else from inside the zip."""

    def __init__(self, data_dir: Path, zip_path: Path):
        self.data_dir = data_dir
        self.zip = zipfile.ZipFile(zip_path) if zip_path.exists() else None

    def _open(self, name: str):
        p = self.data_dir / name
        if p.exists():
            return p
        if self.zip:
            for m in self.zip.namelist():
                if Path(m).name == name:
                    return io.BytesIO(self.zip.read(m))
        raise FileNotFoundError(f"{name} neither in {self.data_dir} nor in the zip")

    def events(self, name: str) -> pd.DataFrame:
        src = self._open(name)
        schema = pq.read_schema(src)
        if hasattr(src, "seek"):
            src.seek(0)
        str_cols = [f.name for f in schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
        return pq.read_table(src, read_dictionary=str_cols).to_pandas()  # strings -> category (memory)

    def csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self._open(name))


# ------------------------------------------------------------------- report utils
def fmt(v, floatfmt: str = "{:.3f}") -> str:
    try:
        if pd.isna(v):
            return "-"
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return floatfmt.format(v)
    return str(v).replace("|", "/").replace("\n", " ")


def md_table(df: pd.DataFrame, max_rows: int = 30, floatfmt: str = "{:.3f}") -> str:
    df = df.head(max_rows)
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in zip(df.index, df.itertuples(index=False)):
        out.append("| " + " | ".join([fmt(idx)] + [fmt(v, floatfmt) for v in row]) + " |")
    return "\n".join(out)


class Report:
    def __init__(self):
        self.lines: list[str] = []

    def h(self, text: str, level: int = 2):
        self.lines += [f"{'#' * level} {text}", ""]

    def p(self, text: str):
        self.lines += [text, ""]

    def why(self, text: str):
        self.lines += [f"> *Why:* {text}", ""]

    def table(self, df: pd.DataFrame, max_rows: int = 30, floatfmt: str = "{:.3f}"):
        self.lines += [md_table(df, max_rows, floatfmt), ""]

    def img(self, rel: Path):
        self.lines += [f"![]({rel.as_posix()})", ""]


def slug(s) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s))[:60]


# ------------------------------------------------------------------ data helpers
def users_of(ev: pd.DataFrame, pages: list[str] | None = None) -> set[str]:
    u = ev["userId"] if pages is None else ev.loc[ev["page"].isin(pages), "userId"]
    return {str(v) for v in u.dropna().unique()} - {""}


def sample_users(ev: pd.DataFrame, n: int) -> pd.DataFrame:
    u = pd.Series(sorted(users_of(ev)))
    keep = set(u.sample(min(n, len(u)), random_state=SEED))
    return ev.loc[ev["userId"].astype("string").isin(keep)].copy()


def share(s: pd.Series) -> pd.Series:
    vc = s.value_counts(normalize=True) * 100
    vc.index = vc.index.astype(str)
    return vc


def user_table(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per user. Provisional features for EDA - not the final feature pipeline."""
    uid = ev["userId"]
    cols = ["userId", "sessionId", "page", "time", "registration", "length", "artist",
            "level", "gender", "location", "userAgent"]
    e = ev.loc[uid.notna() & ~uid.isin([""]) & ~ev["page"].isin(LEAK_PAGES), cols].reset_index(drop=True)
    e["userId"] = e["userId"].astype("category").cat.remove_unused_categories()
    key = e["userId"]
    g = e.groupby("userId", observed=True)
    first, last = g["time"].min(), g["time"].max()
    t = pd.DataFrame({
        "first": first, "last": last,
        "n_events": g.size(),
        "n_sessions": g["sessionId"].nunique(),
        "active_days": e["time"].dt.floor("D").groupby(key, observed=True).nunique(),
        "span_days": (last - first).dt.total_seconds() / 86400,
        "tenure_days": (last - g["registration"].min()).dt.total_seconds() / 86400,
        "n_songs": (e["page"] == "NextSong").groupby(key, observed=True).sum(),
        "listen_hours": g["length"].sum() / 3600,
        "n_artists": g["artist"].nunique(),
        "level_changed": (g["level"].nunique() > 1).astype(int),
    })
    t["events_per_active_day"] = t["n_events"] / t["active_days"]
    t["songs_per_session"] = t["n_songs"] / t["n_sessions"]
    t["active_day_ratio"] = t["active_days"] / np.floor(t["span_days"] + 1)
    t["artist_diversity"] = t["n_artists"] / t["n_songs"].where(t["n_songs"] > 0)

    pc = e.groupby(["userId", "page"], observed=True).size().unstack(fill_value=0)
    pc.columns = [f"share_{slug(c)}" for c in pc.columns]
    t = t.join(pc.div(pc.sum(axis=1), axis=0))

    small = e[["userId", "time", "level"]]
    last_idx = small.groupby("userId", observed=True)["time"].idxmax()
    t["level_last"] = pd.Series(small.loc[last_idx.to_numpy(), "level"].astype(str).to_numpy(), index=last_idx.index)

    def first_str(col):
        return g[col].first().astype("string").fillna("NA")

    t["gender"] = first_str("gender")
    t["state"] = first_str("location").str.split(", ").str[-1].str[:2]
    ua = first_str("userAgent")
    t["platform"] = np.select([ua.str.contains(p, regex=True).fillna(False).to_numpy(dtype=bool)
                               for p in PLATFORMS.values()], list(PLATFORMS), "other")
    t.index = t.index.astype(str)
    t.index.name = "userId"
    return t.replace([np.inf, -np.inf], np.nan)


def auc(y: pd.Series, x: pd.Series) -> float:
    m = x.notna()
    if m.sum() < 30 or y[m].nunique() < 2 or x[m].nunique() < 2:
        return np.nan
    return float(roc_auc_score(y[m], x[m].astype(float)))


def oof_te_auc(x: pd.Series, y: pd.Series, folds: int = 5, smooth: int = 20) -> float:
    """AUC of an out-of-fold smoothed target encoding: comparable signal metric for categoricals."""
    xs = x.astype("string").fillna("__NA__")
    if xs.nunique() < 2:
        return np.nan
    yv, prior = y.to_numpy(), float(y.mean())
    oof = np.empty(len(xs))
    for tri, vai in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(np.zeros(len(yv)), yv):
        st = pd.DataFrame({"x": xs.iloc[tri].to_numpy(), "y": yv[tri]}).groupby("x")["y"].agg(["sum", "count"])
        te = (st["sum"] + prior * smooth) / (st["count"] + smooth)
        oof[vai] = xs.iloc[vai].map(te).astype("float64").fillna(prior).to_numpy()
    return float(roc_auc_score(yv, oof))


def _psi(pa_, pb_) -> float:
    pa_, pb_ = np.clip(pa_, 1e-6, None), np.clip(pb_, 1e-6, None)
    return float(np.sum((pa_ - pb_) * np.log(pa_ / pb_)))


def psi_num(a: pd.Series, b: pd.Series, bins: int = 10) -> float:
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    if len(av) < 2 or len(bv) < 2 or a.nunique() < 2:
        return np.nan
    inner = np.unique(np.quantile(av, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(inner) < 1:
        return np.nan
    k = len(inner) + 1
    pa_ = np.bincount(np.searchsorted(inner, av, side="right"), minlength=k) / len(av)
    pb_ = np.bincount(np.searchsorted(inner, bv, side="right"), minlength=k) / len(bv)
    return _psi(pa_, pb_)


def psi_cat(a: pd.Series, b: pd.Series, top: int = 30) -> float:
    a, b = a.astype("string").fillna("NA"), b.astype("string").fillna("NA")
    levels = a.value_counts().index[:top]
    pa_ = a.where(a.isin(levels), "__other__").value_counts(normalize=True)
    pb_ = b.where(b.isin(levels), "__other__").value_counts(normalize=True)
    idx = pa_.index.union(pb_.index)
    return _psi(pa_.reindex(idx, fill_value=0).to_numpy(), pb_.reindex(idx, fill_value=0).to_numpy())


def adversarial(tr, te, num, cat, folds: int = 5):
    """Train a model to tell train rows from test rows. AUC 0.5 = same distribution."""
    import lightgbm as lgb

    cols = num + cat
    if not cols or len(tr) < 50 or len(te) < 50:
        return np.nan, None
    X = pd.concat([tr[cols], te[cols]], ignore_index=True)
    t = np.r_[np.zeros(len(tr), int), np.ones(len(te), int)]
    for c in cat:
        X[c] = X[c].astype("string").astype("category")
    X.columns = [f"f{i}" for i in range(len(cols))]
    oof, gain = np.zeros(len(X)), np.zeros(len(cols))
    for tri, vai in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, t):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
        m.fit(X.iloc[tri], t[tri])
        oof[vai] = m.predict_proba(X.iloc[vai])[:, 1]
        gain += m.booster_.feature_importance(importance_type="gain")
    return float(roc_auc_score(t, oof)), pd.Series(gain / folds, index=cols)


def rate_table(x: pd.Series, y: pd.Series, max_levels: int = 15) -> pd.DataFrame:
    xs = x.astype("string").fillna("NA")
    g = y.groupby(xs).agg(rate="mean", n="size").sort_values("n", ascending=False)
    g.index = g.index.astype(str)
    if len(g) > max_levels:
        rest, g = g.iloc[max_levels:], g.iloc[:max_levels].copy()
        g.loc[f"other ({len(rest)} levels)"] = [(rest["rate"] * rest["n"]).sum() / rest["n"].sum(), rest["n"].sum()]
    return g


# ------------------------------------------------------------------------- plots
def save(fig, path: Path):
    fig.savefig(path)
    plt.close(fig)


def plot_hbar(values: pd.Series, title: str, xlabel: str, path: Path, left: float = 0.0, top: int = 25):
    s = values.dropna().head(top).iloc[::-1]
    if s.empty:
        return False
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1.4))
    ax.barh([str(i)[:40] for i in s.index], s.to_numpy() - left, left=left, color=C_NEG, height=0.68)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    save(fig, path)
    return True


def plot_daily(tr_t: pd.Series, te_t: pd.Series, path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for s, col, lab in ((tr_t, C_TRAIN, "train"), (te_t, C_TEST, "test")):
        vc = s.dt.floor("D").value_counts().sort_index()
        ax.plot(vc.index, vc.to_numpy(), color=col, label=lab)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Events per day")
    ax.legend()
    save(fig, path)


def plot_target(n_neg: int, n_pos: int, path: Path):
    vals, tot = [n_neg, n_pos], n_neg + n_pos
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bars = ax.bar(["retained", "churned"], vals, color=[C_NEG, C_POS], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{v / tot:.1%}", ha="center", va="bottom")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("Train users by provisional label")
    ax.grid(axis="x", visible=False)
    save(fig, path)


def plot_lift(lift: pd.Series, path: Path):
    s = lift.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0].sort_values()
    if s.empty:
        return False
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1.6))
    ax.barh([str(i)[:36] for i in s.index], s.to_numpy() - 1, left=1, height=0.68,
            color=[C_POS if v >= 1 else C_NEG for v in s])
    ax.axvline(1, color=C_TEXT2, lw=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xlabel("mean page share, churned / retained (log scale)")
    ax.set_title("What churners do differently")
    ax.legend(handles=[Patch(color=C_POS, label="more frequent among churners"),
                       Patch(color=C_NEG, label="less frequent among churners")], loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, path)
    return True


def plot_numeric(x: pd.Series, y: pd.Series, c: str, path: Path, overall: float):
    m = x.notna()
    xv, yv = x[m].astype(float), y[m]
    lo, hi = xv.quantile([0.005, 0.995])
    if hi <= lo:
        return False
    keep = (xv >= lo) & (xv <= hi)
    bins = np.linspace(lo, hi, 40)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for cls, col, lab in ((0, C_NEG, "retained"), (1, C_POS, "churned")):
        a1.hist(xv[keep & (yv == cls)], bins=bins, density=True, histtype="step", lw=2, color=col, label=lab)
    a1.set_title(f"{c}: distribution by class")
    a1.set_ylabel("density")
    a1.legend()
    q = pd.qcut(xv, 10, duplicates="drop")
    g = (pd.DataFrame({"x": xv, "y": yv, "q": q}).groupby("q", observed=True)
         .agg(x=("x", "median"), rate=("y", "mean")))
    a2.plot(g["x"], g["rate"], marker="o", color=C_POS)
    a2.axhline(overall, color=C_TEXT2, ls="--", lw=1)
    a2.text(a2.get_xlim()[0], overall, " overall", color=C_TEXT2, va="bottom", fontsize=9)
    a2.yaxis.set_major_formatter(PercentFormatter(1.0))
    a2.set_title(f"{c}: churn rate by decile", fontsize=11)
    a2.set_xlabel(f"{c} (decile median)")
    save(fig, path)
    return True


def plot_rate_by_level(g: pd.DataFrame, title: str, path: Path, overall: float):
    g = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(g) + 1.3))
    ax.barh([str(i)[:32] for i in g.index], g["rate"], color=C_POS, height=0.68)
    xmax = float(max(g["rate"].max(), overall))
    ax.axvline(overall, color=C_TEXT2, ls="--", lw=1)
    ax.text(overall, len(g) - 0.4, f" overall {overall:.1%}", color=C_TEXT2, fontsize=9, va="bottom")
    for i, (r, n) in enumerate(zip(g["rate"], g["n"])):
        ax.text(r + xmax * 0.01, i, f"{r:.1%} · n={int(n):,}", va="center", fontsize=8.5, color=C_TEXT2)
    ax.set_xlim(0, xmax * 1.4)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(title)
    ax.set_xlabel("churn rate")
    ax.grid(axis="y", visible=False)
    save(fig, path)


def plot_corr(corr: pd.DataFrame, path: Path):
    n = len(corr)
    labels = [str(c)[:24] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(0.32 * n + 3, 0.32 * n + 2.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.grid(False)
    ax.set_title("Spearman correlation of user features")
    fig.colorbar(im, ax=ax, fraction=0.04, label="ρ")
    save(fig, path)


# -------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description="EDA for churn-prediction-26-27")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--zip", type=Path, default=ROOT / "data" / "churn-prediction-26-27.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "drive" / "outputs" / "eda")
    ap.add_argument("--users", type=int, help="keep only N random users per set (smoke test)")
    ap.add_argument("--top", type=int, default=12, help="features per type to plot")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    fig_dir, tab_dir = args.out / "figures", args.out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    rep, flags = Report(), []

    def flag(finding: str, implication: str):
        flags.append((finding, implication))

    def figure(name: str) -> Path:
        return fig_dir / f"{slug(name)}.png"

    def rel(p: Path) -> Path:
        return p.relative_to(args.out)

    # ================================================================ load
    log("loading events")
    src = Source(args.data_dir, args.zip)
    tr, te = src.events("train.parquet"), src.events("test.parquet")
    sub = src.csv("example_submission.csv")
    if args.users:
        tr, te = sample_users(tr, args.users), sample_users(te, args.users)
    log(f"train events {tr.shape}, test events {te.shape}")

    users_tr, users_te = users_of(tr), users_of(te)
    sub_id = sub.columns[0]
    sub_ids = set(sub[sub_id].astype(str))
    in_test = len(sub_ids & users_te) / max(len(sub_ids), 1)
    in_train = len(sub_ids & users_tr) / max(len(sub_ids), 1)
    both = users_tr & users_te
    overview = pd.DataFrame({"value": {
        "train events": len(tr), "test events": len(te),
        "train users": len(users_tr), "test users": len(users_te), "users in both": len(both),
        "train time": f"{tr['time'].min()} -> {tr['time'].max()}",
        "test time": f"{te['time'].min()} -> {te['time'].max()}",
        "train memory (MB)": round(tr.memory_usage(deep=True).sum() / 2**20, 1),
        "submission rows": len(sub), "submission columns": ", ".join(map(str, sub.columns)),
        f"submission `{sub_id}` found in test userIds": f"{in_test:.1%}",
        f"submission `{sub_id}` found in train userIds": f"{in_train:.1%}",
    }})
    if pd.api.types.is_numeric_dtype(tr.index):
        overview.loc["original row index train/test"] = (f"{tr.index.min():,}-{tr.index.max():,} / "
                                                         f"{te.index.min():,}-{te.index.max():,}")
    overview.index.name = "item"

    if in_test > 0.99:
        flag(f"submission `{sub_id}` = test userId (one row per test user)",
             "prediction unit is the USER, not the event -> aggregate events into a user table")
    else:
        flag(f"only {in_test:.1%} of submission ids match test userIds",
             "clarify what the submission id refers to before building anything")
    if len(users_tr) < 50_000:
        flag(f"only {len(users_tr):,} train users (= rows at the prediction unit)",
             "small data: CV variance is high -> repeated stratified K-fold, simple/regularized models, little tuning")
    pii = [c for c in PII_COLS if c in tr.columns]
    if pii:
        flag(f"personal data present: {pii}", "drop immediately, never use as features; mention data protection")

    # ======================================================= A1. event quality
    log("A1 event-level quality")
    rep.h("A1. Event-level data quality")
    rep.why("Separates structural gaps (songs only exist on NextSong events) from real data problems.")
    miss = pd.DataFrame({"missing_train_%": tr.isna().mean() * 100, "missing_test_%": te.isna().mean() * 100})
    miss.index.name = "column"
    rep.table(miss.sort_values("missing_train_%", ascending=False), floatfmt="{:.2f}")
    is_song = tr["page"] == "NextSong"
    rep.p(f"Missing `song` - on NextSong events: **{tr.loc[is_song, 'song'].isna().mean():.2%}**, "
          f"on all other events: **{tr.loc[~is_song, 'song'].isna().mean():.2%}** (structural if ~0% / ~100%)")
    empty = tr["userId"].isna() | tr["userId"].isin([""])
    auth_empty = tr.loc[empty, "auth"].value_counts(normalize=True).head(4)
    rep.p(f"Events without userId: **{empty.mean():.2%}** · their auth: "
          + ", ".join(f"{k} {v:.0%}" for k, v in auth_empty.items() if v > 0))
    if empty.any():
        flag(f"{empty.mean():.1%} of events have no userId (logged out / guest)",
             "cannot be attributed to a user -> excluded from user features")
    n_dup = int(pd.util.hash_pandas_object(tr, index=False).duplicated().sum())
    rep.p(f"Fully duplicated events (train): **{n_dup:,}**")
    if n_dup:
        flag(f"{n_dup:,} duplicated events in train", "deduplicate before aggregating, else counts are inflated")
    if {"ts", "time"} <= set(tr.columns):
        s = tr[["ts", "time"]].dropna().head(100_000)
        ms = (s["time"] - pd.Timestamp(0)).dt.total_seconds() * 1000
        if np.isclose(ms.to_numpy(), s["ts"].to_numpy(dtype=float), atol=1).mean() > 0.99:
            flag("`ts` is the same information as `time`", "drop `ts`")

    # ============================================== A2. time coverage & split
    log("A2 time coverage and split structure")
    rep.h("A2. Time coverage & how train/test are split")
    rep.why("The split mechanism (by user or by time) dictates the validation scheme. "
            "CV must reproduce it, otherwise the CV score is fiction.")
    p = figure("A2_events_per_day")
    plot_daily(tr["time"], te["time"], p)
    rep.img(rel(p))
    rep.p(f"Users in both sets: **{len(both):,}**")
    if not both:
        flag("no user appears in both train and test (split by user)",
             "GroupKFold/StratifiedKFold over USERS; never let one user's events land in two folds")
    else:
        flag(f"{len(both):,} users appear in both sets", "split is (partly) by time -> validate out-of-time")
    if te["time"].min() > tr["time"].max():
        flag("test period starts after train period", "out-of-time problem -> time-based validation")

    # ================================================= A3. label diagnostics
    log("A3 label diagnostics")
    rep.h("A3. Label diagnostics (what is churn?)")
    rep.why("No target column exists: the label is a definition. Check where the churn event appears "
            "and whether test logs contain it - this is the core leakage question.")
    pages = pd.DataFrame({"train_%": share(tr["page"]), "test_%": share(te["page"])}).fillna(0)
    pages.index.name = "page"
    pages = pages.sort_values("train_%", ascending=False)
    pages.to_csv(tab_dir / "pages.csv")
    rep.table(pages, max_rows=40)
    auth = pd.DataFrame({"train_%": share(tr["auth"]), "test_%": share(te["auth"])}).fillna(0)
    auth.index.name = "auth"
    rep.table(auth)

    churned_tr, churned_te = users_of(tr, CHURN_PAGES), users_of(te, CHURN_PAGES)
    rep.p(f"Users with {CHURN_PAGES}: train **{len(churned_tr):,}** "
          f"({len(churned_tr) / max(len(users_tr), 1):.1%}) · test **{len(churned_te):,}**")
    if not churned_tr:
        flag(f"no {CHURN_PAGES} events in train", "label definition unknown -> read the competition text; "
             "label-dependent sections skipped")
    if churned_te:
        flag(f"{len(churned_te):,} test users contain the churn event",
             "label is readable from test logs (leak) or the target refers to a later window -> clarify")
    elif churned_tr:
        flag("test logs contain no churn events, train logs do",
             "test history ends BEFORE churn -> build train features only from events before a cutoff "
             "(simulate the test situation); otherwise the Cancel funnel and the cut history leak the label")

    log("building user tables")
    ut_tr, ut_te = user_table(tr), user_table(te)
    ut_tr["days_to_end"] = (tr["time"].max() - ut_tr["last"]).dt.total_seconds() / 86400
    ut_te["days_to_end"] = (te["time"].max() - ut_te["last"]).dt.total_seconds() / 86400
    y = pd.Series(ut_tr.index.isin(churned_tr).astype(int), index=ut_tr.index, name="churn")
    has_label = 0 < y.sum() < len(y)
    pd.concat([ut_tr, y], axis=1).to_csv(tab_dir / "user_table_train.csv")

    window_cols = ["days_to_end", "span_days", "active_days", "n_events"]
    win = pd.DataFrame({"test users": ut_te[window_cols].median()})
    if has_label:
        win.insert(0, "train churned", ut_tr.loc[y == 1, window_cols].median())
        win.insert(0, "train retained", ut_tr.loc[y == 0, window_cols].median())
    win.index.name = "median per user"
    rep.p("Observation window per group (medians) - compare which train group the test users resemble:")
    rep.table(win, floatfmt="{:.1f}")
    if has_label and win.loc["days_to_end", "train churned"] > win.loc["days_to_end", "train retained"] + 3:
        flag("churned users' history stops at cancellation, retained users' runs to the end",
             "recency and raw volume counts encode the label by construction -> fixed observation window, "
             "rates instead of counts")

    # =================================================== B. user-level EDA
    features = [c for c in ut_tr.columns if c not in EXCLUDE]
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(ut_tr[c])]
    num = [c for c in features if c not in cat]
    sig = pd.DataFrame()
    overall = float(y.mean())

    if has_label:
        log("B1 user-level signal")
        rep.h("B1. User level: label & univariate signal")
        rep.why("Ranks provisional user features by stand-alone power (AUC, 0.5 = none). Compare with your "
                "own hypotheses first. AUC near 1.0 = leakage alarm, not a gift.")
        p = figure("B1_label")
        plot_target(int((y == 0).sum()), int(y.sum()), p)
        rep.img(rel(p))
        if overall < 0.2 or overall > 0.8:
            flag(f"imbalanced label ({overall:.1%} churned users)",
                 "stratified folds; judge by the competition metric (+ PR-AUC), never accuracy")
        rows = []
        for c in features:
            x = ut_tr[c]
            if c in cat:
                a, kind, direction = oof_te_auc(x, y), "categorical", "n/a"
            else:
                a, kind = auc(y, x), "numeric"
                direction = "n/a" if np.isnan(a) else ("higher -> more churn" if a >= 0.5 else "higher -> less churn")
                a = max(a, 1 - a) if not np.isnan(a) else a
            rows.append({"feature": c, "type": kind, "auc": a, "direction": direction,
                         "missing_%": x.isna().mean() * 100, "n_unique": int(x.nunique())})
        sig = pd.DataFrame(rows).set_index("feature").sort_values("auc", ascending=False)
        sig.to_csv(tab_dir / "signal_ranking.csv")
        labels = pd.Series(sig["auc"].to_numpy(), index=[f"{i} [{t[:3]}]" for i, t in zip(sig.index, sig["type"])])
        p = figure("B1_signal_ranking")
        if plot_hbar(labels, "Univariate signal of user features (top 25)", "AUC (0.5 = no signal)", p, left=0.5):
            rep.img(rel(p))
        rep.table(sig, max_rows=40)
        leak = sig.index[sig["auc"] >= 0.9].tolist()
        if leak:
            flag(f"single features with AUC >= 0.9: {leak}",
                 "almost certainly window/label leakage -> recompute in a fixed pre-cutoff window and re-check")

        share_cols = [c for c in num if c.startswith("share_")]
        if share_cols:
            lift = pd.DataFrame({"retained_%": ut_tr.loc[y == 0, share_cols].mean() * 100,
                                 "churned_%": ut_tr.loc[y == 1, share_cols].mean() * 100})
            lift["lift"] = lift["churned_%"] / lift["retained_%"].replace(0, np.nan)
            lift.index = [c.removeprefix("share_") for c in lift.index]
            lift.index.name = "page"
            lift = lift.sort_values("lift", ascending=False)
            p = figure("B1_page_lift")
            if plot_lift(lift["lift"], p):
                rep.img(rel(p))
            rep.table(lift, max_rows=40)

        # ------------------------------------------------ B2. numeric
        log("B2 numeric user features")
        rep.h("B2. Numeric user features")
        rep.why("Skew/outliers decide transforms for linear models; decile curves show monotone vs. "
                "non-linear effects - story material for the presentation.")
        X = ut_tr[num].astype("float64")
        prof = X.describe(percentiles=[0.01, 0.5, 0.99]).T
        prof["skew"] = X.skew()
        prof["zeros_%"] = (X == 0).mean() * 100
        prof = prof.loc[[c for c in sig.index if c in prof.index]]
        prof.index.name = "feature"
        prof.to_csv(tab_dir / "numeric_profile.csv")
        rep.table(prof[["mean", "std", "min", "1%", "50%", "99%", "max", "skew", "zeros_%"]],
                  max_rows=40, floatfmt="{:.3g}")
        skewed = prof.index[prof["skew"].abs() > 2].tolist()
        if skewed:
            flag(f"{len(skewed)} heavily skewed user features (|skew| > 2)",
                 "log/rank transform for linear models; irrelevant for tree models")
        for c in [c for c in sig.index if c in num and sig.loc[c, "n_unique"] > 10][: args.top]:
            p = figure(f"B2_num_{c}")
            if plot_numeric(ut_tr[c], y, c, p, overall):
                rep.img(rel(p))

        # ------------------------------------------------ B3. categorical
        log("B3 categorical user features")
        rep.h("B3. Categorical user features")
        rep.why("Churn rate per segment (subscription level, platform, region) - the most presentable insight.")
        for c in [c for c in sig.index if c in cat or (c in num and sig.loc[c, "n_unique"] <= 10)][: args.top]:
            p = figure(f"B3_cat_{c}")
            plot_rate_by_level(rate_table(ut_tr[c], y), f"{c}: churn rate by level", p, overall)
            rep.img(rel(p))

    # ---------------------------------------------------- B4. correlation
    log("B4 correlation")
    rep.h("B4. Correlation of user features (Spearman)")
    rep.why("Redundant features blur coefficients and importances (interpretation in the defense); "
            "they hardly hurt tree models.")
    if len(num) >= 2:
        corr = ut_tr[num].astype("float64").corr(method="spearman")
        corr.to_csv(tab_dir / "correlation_spearman.csv")
        upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        pairs = corr.where(upper).stack().dropna().rename("rho").to_frame()
        pairs["abs"] = pairs["rho"].abs()
        pairs = pairs.sort_values("abs", ascending=False)
        order = [c for c in sig.index if c in num][:30] if len(sig) else num[:30]
        p = figure("B4_correlation")
        plot_corr(corr.loc[order, order], p)
        rep.img(rel(p))
        tp = pairs.head(15)[["rho"]].copy()
        tp.index = [f"{a} ~ {b}" for a, b in tp.index]
        tp.index.name = "pair"
        rep.table(tp)
        n_high = int((pairs["abs"] >= 0.9).sum())
        if n_high:
            flag(f"{n_high} user-feature pairs with |rho| >= 0.9",
                 "keep one per pair for linear models and importance plots; justify the choice")

    # ------------------------------------------------------- B5. shift
    log("B5 train/test shift (adversarial validation)")
    rep.h("B5. Train vs. test users (shift)")
    rep.why("If a model can tell train users from test users, CV overstates the leaderboard. With truncated "
            "test logs, volume/window features should be the separators - that confirms the cutoff hypothesis.")
    rows = []
    for c in num + cat:
        a, b = ut_tr[c], ut_te[c] if c in ut_te.columns else pd.Series(dtype=float)
        if c in num:
            aa, bb = a.dropna().astype(float), b.dropna().astype(float)
            ks = float(ks_2samp(aa, bb).statistic) if len(aa) > 1 and len(bb) > 1 else np.nan
            rows.append({"feature": c, "ks": ks, "psi": psi_num(aa, bb)})
        else:
            rows.append({"feature": c, "ks": np.nan, "psi": psi_cat(a, b)})
    shift = pd.DataFrame(rows, columns=["feature", "ks", "psi"]).set_index("feature")
    common = [c for c in num + cat if c in ut_te.columns]
    adv_auc, imp = adversarial(ut_tr, ut_te, [c for c in num if c in common], [c for c in cat if c in common])
    if imp is not None:
        shift["adv_gain_%"] = (imp / max(imp.sum(), 1e-12) * 100).reindex(shift.index)
        shift = shift.sort_values("adv_gain_%", ascending=False)
        p = figure("B5_adversarial_importance")
        if plot_hbar(shift["adv_gain_%"], f"What separates train from test users (AUC {adv_auc:.3f})",
                     "share of adversarial gain (%)", p, top=20):
            rep.img(rel(p))
    shift.to_csv(tab_dir / "shift.csv")
    rep.p(f"Adversarial AUC (LightGBM, 5-fold): **{adv_auc:.3f}** (0.5 = indistinguishable) · "
          "PSI: <0.1 stable, 0.1-0.25 moderate, >0.25 major")
    rep.table(shift, max_rows=20)
    if adv_auc > 0.6:
        flag(f"train and test users differ (adversarial AUC {adv_auc:.3f}); drivers: {shift.index[:5].tolist()}",
             "CV on naive features will be optimistic -> align feature windows with the test situation")
    elif adv_auc < 0.55:
        flag(f"train and test users look alike (adversarial AUC {adv_auc:.3f})",
             "stratified K-fold over users represents the test set -> trust CV over the public leaderboard")
    elif not np.isnan(adv_auc):
        flag(f"mild train/test difference (adversarial AUC {adv_auc:.3f})", "inspect the top drivers")

    # ------------------------------------------------------------- write
    doc = Report()
    doc.h("EDA report - churn-prediction-26-27", 1)
    doc.p(f"Generated {time.strftime('%Y-%m-%d %H:%M')} · provisional label: user has {CHURN_PAGES}"
          + (f" · **SMOKE TEST ({args.users} users per set)**" if args.users else ""))
    doc.h("0. Overview")
    doc.table(overview)
    doc.h("Findings -> implications")
    doc.why("Links EDA to modeling decisions. Every modeling choice in the defense should trace back to a row here.")
    doc.table(pd.DataFrame(flags, columns=["finding", "implication"]).set_index("finding"), max_rows=100)
    doc.lines += rep.lines
    (args.out / "report.md").write_text("\n".join(doc.lines), encoding="utf-8")

    log("done")
    print("\nFINDINGS -> IMPLICATIONS")
    for f, i in flags:
        print(f" - {f}\n     -> {i}")
    print(f"\nreport: {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
