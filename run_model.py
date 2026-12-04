
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocessing import preprocess_data
from src.model import train_model, predict_fraud

DATA_PATH = "data/raw/paysim.csv"

# Load first 100,000 transactions
df = preprocess_data(DATA_PATH, sample_size=100000)

# Use transaction details only for this initial baseline
numeric_features = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

X = df[numeric_features].copy()
X = np.log1p(X.clip(lower=0))

# Include transaction type
X = pd.concat(
    [X, pd.get_dummies(df["type"], dtype=int)],
    axis=1
)

y = df["isFraud"].astype(int)

# Chronological 80/20 split
X_train, X_test = X.iloc[:80000], X.iloc[80000:]
y_test = y.iloc[80000:]

print("\nTraining Isolation Forest...")
model = train_model(X_train)

print("Predicting test transactions...")
predictions = predict_fraud(model, X_test)

# Evaluation
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

fpr = fp / (fp + tn) if (fp + tn) else 0

print(f"False Positive Rate: {fpr:.4%}")
print(f"Fraud detected: {tp}")
print(f"Fraud missed: {fn}")
print(f"Alerts generated: {predictions.sum()}")
