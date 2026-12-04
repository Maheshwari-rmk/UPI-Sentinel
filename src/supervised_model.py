
from sklearn.ensemble import RandomForestClassifier


def train_supervised_model(X, y):

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model


def predict_supervised(model, X):

    return model.predict(X)
