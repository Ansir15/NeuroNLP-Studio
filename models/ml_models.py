import pandas as pd

from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def run_ml(file_path):

    df = pd.read_csv(file_path)
    df = df.dropna(axis=1, how="all")

    if df.shape[1] < 2:
        return "Dataset must contain at least one feature column and one target column."

    target_col = "diagnosis" if "diagnosis" in df.columns else df.columns[-1]
    y = df[target_col].fillna("missing")
    X = df.drop(columns=[target_col])

    for col in ["id", "ID", "Id"]:
        if col in X.columns:
            X = X.drop(columns=[col])

    X = X.dropna(axis=1, how="all")

    for col in X.columns:
        if not is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].fillna("missing").astype(str))
        else:
            X[col] = X[col].fillna(X[col].median())

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).dropna(axis=1, how="all")

    if X.empty:
        return "Dataset contains no usable feature columns after preprocessing."

    if not is_numeric_dtype(y):
        y = LabelEncoder().fit_transform(y.astype(str))
    else:
        y = y.fillna(y.median())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier()

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    return f"Random Forest Accuracy: {acc:.2f}"
