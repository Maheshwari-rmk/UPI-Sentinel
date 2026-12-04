"""Step 6: risk model, cost-aware priority and reasons."""
import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError:
    xgb = None
from sklearn.ensemble import RandomForestClassifier

BEHAVIOUR = ["amount", "history_count", "personal_zscore", "adaptive_threshold", "excess_over_threshold"]
NETWORK = ["is_trusted_contact", "receiver_unique_senders", "receiver_forward_ratio",
           "sender_unique_receivers", "sender_recent_senders", "pass_through_ratio"]

TEXT = {
    "amount": "payment amount",
    "history_count": "amount of past history",
    "personal_zscore": "how unusual the amount is for this sender",
    "adaptive_threshold": "confidence in sender history",
    "excess_over_threshold": "amount versus this sender's own limit",
    "is_trusted_contact": "whether sender has paid this receiver before",
    "receiver_unique_senders": "number of people paying this receiver",
    "receiver_forward_ratio": "how much the receiver sends onward",
    "sender_unique_receivers": "number of accounts this sender pays",
    "sender_recent_senders": "number of people who paid this sender in the last day",
    "pass_through_ratio": "this payment as a share of money received in the last day",
}


def train(X, y):
    if xgb is not None:
        model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                  random_state=42, eval_metric="logloss")
    else:
        model = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                       random_state=42, n_jobs=-1)
    return model.fit(X, y)


def score(model, X):
    return model.predict_proba(X)[:, 1]


def contributions(model, X, background):
    """Per-row effect of each feature. XGBoost: SHAP values.
    Otherwise: how much the score drops if the feature is set to a typical value."""
    if xgb is not None and isinstance(model, xgb.XGBClassifier):
        return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    base = score(model, X)
    out = np.zeros(X.shape)
    for j, col in enumerate(X.columns):
        changed = X.copy()
        changed[col] = background[col].median()
        out[:, j] = base - score(model, changed)
    return out


def explain(model, X, background, flagged):
    effects = contributions(model, X, background)
    reasons = []
    for i, is_flagged in enumerate(flagged):
        order = np.argsort(effects[i])
        picks = order[::-1][:3] if is_flagged else order[:3]
        parts = [f"{TEXT[X.columns[j]]} ({X.iloc[i, j]:.2f})" for j in picks
                 if (effects[i, j] > 0.005 if is_flagged else effects[i, j] < -0.005)]
        lead = "Flagged: " if is_flagged else "Cleared: "
        reasons.append(lead + ("; ".join(parts) if parts else "no single strong factor"))
    return reasons


def prioritise(df):
    df = df.copy()
    df["risk_score"] = (df["risk_probability"] * 100).round(2)
    df["priority_exposure"] = (df["risk_probability"] * df["amount"]).round(2)
    return df.sort_values(["flagged", "priority_exposure"], ascending=False)
