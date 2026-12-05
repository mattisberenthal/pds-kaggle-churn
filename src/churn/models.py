"""The model: a logistic regression and a LightGBM, and an ensemble that averages the two."""

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.features import CATEGORICAL

# Strong regularization works best here. Churn is close to a random draw on days with a risk page, so the labels
# are very noisy. Bigger trees and a weaker penalty were worse on the local holdouts.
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


def signed_log1p(X):
    """Fill missing values with 0 and shrink big values with log(1 + x), keeping the sign (trends can be negative)."""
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


def make_lgbm():
    """LightGBM on the raw features. It handles missing values and categories by itself."""
    return lgb.LGBMClassifier(**LGB_PARAMS)


def make_ensemble(numeric):
    """Both models together: soft voting takes the mean of their predicted probabilities."""
    members = [("lgbm", make_lgbm()), ("logreg", make_logreg(numeric))]
    return VotingClassifier(members, voting="soft")
