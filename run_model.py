

import pandas as pd
import numpy as np

from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.preprocessing import preprocess_data
from src.supervised_model import train_supervised_model

DATA_PATH = "data/raw/paysim.csv"
SAMPLE_SIZE = 500000

print("Loading dataset...")
df = preprocess_data(DATA_PATH, sample_size=SAMPLE_SIZE)

# Select transaction features
features = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_deviation",
    "previous_transactions",
    "previous_avg_amount"
]

X = df[features].copy()
X = np.log1p(X.clip(lower=0))

X = pd.concat(
    [X, pd.get_dummies(df["type"], dtype=int)],
    axis=1
)

y = df["isFraud"].astype(int)

# Chronological 60/20/20 split
n = len(df)

train_end = int(n * 0.60)
val_end = int(n * 0.80)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("\nTRANSACTION SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nFRAUD DISTRIBUTION")
print("Training fraud:", y_train.sum())
print("Validation fraud:", y_val.sum())
print("Testing fraud:", y_test.sum())

# Train Random Forest
print("\nTraining Random Forest...")

model = train_supervised_model(X_train, y_train)

# Get fraud probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]

# Evaluate different thresholds
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

print("\nTHRESHOLD COMPARISON ON VALIDATION DATA")

print(
    f"{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'False Alerts':<15}"
    f"{'Fraud Caught':<15}"
)

for threshold in thresholds:

    predictions = (val_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"{threshold:<12.1f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{fp:<15}"
        f"{tp:<15}"
    )


# Final evaluation on untouched test data
print("\nFINAL TEST: RANDOM FOREST")

selected_threshold = 0.8

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

print("Selected threshold:", selected_threshold)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

print("\nPrecision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("Fraud detected:", tp)
print("Fraud missed:", fn)
print("False alerts:", fp)
print("Total alerts:", tp + fp)
print("False Positive Rate:", round(fp / (fp + tn), 6))

print("\nThreshold comparison completed.")
