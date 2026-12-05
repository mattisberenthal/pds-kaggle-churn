import numpy as np
import pandas as pd

from churn.models import make_ensemble, make_lgbm, make_logreg, signed_log1p

NUMERIC = ["rate", "noise"]


def toy(n=2000):
    # LightGBM needs 400 rows per leaf (min_child_samples): with too few rows it cannot split at all
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(n) < 0.3).astype(int))
    X = pd.DataFrame(
        {
            "rate": y * 2 + rng.normal(0, 1, n),
            "noise": rng.normal(0, 1, n),
            "platform": pd.Categorical(rng.choice(["iOS", "Windows"], n), ["iOS", "Windows", "Mac", "Linux"]),
            "gender": pd.Categorical(rng.choice(["M", "F"], n), ["M", "F"]),
        }
    )
    return X, y


def test_signed_log1p_fills_missing_and_keeps_sign():
    out = signed_log1p(np.array([[np.nan, -np.e + 1, np.e - 1]]))
    np.testing.assert_allclose(out, [[0, -1, 1]])


def test_ensemble_averages_member_probabilities():
    X, y = toy()
    p_lgbm = make_lgbm().fit(X, y).predict_proba(X)
    p_logreg = make_logreg(NUMERIC).fit(X, y).predict_proba(X)
    p_ensemble = make_ensemble(NUMERIC).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p_ensemble, (p_lgbm + p_logreg) / 2)


def test_every_model_learns_a_clear_signal():
    X, y = toy()
    for model in [make_lgbm(), make_logreg(NUMERIC), make_ensemble(NUMERIC)]:
        p = model.fit(X, y).predict_proba(X)[:, 1]
        assert p.shape == (len(X),) and p[y == 1].mean() > p[y == 0].mean() + 0.2
