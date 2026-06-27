import pandas as pd
import numpy as np

from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def run_dl(file_path):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense

    df = pd.read_csv(file_path)
    df = df.dropna(axis=1, how="all")

    if df.shape[1] < 2:
        return "Dataset must contain at least one feature column and one target column."

    for col in df.columns:
        if not is_numeric_dtype(df[col]):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].fillna("missing").astype(str))
        else:
            df[col] = df[col].fillna(df[col].median())

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True))
    df = df.dropna()

    if df.empty:
        return "Dataset contains no usable numeric rows after preprocessing."

    X = df.iloc[:, :-1].astype("float32").values
    y = df.iloc[:, -1].values

    unique_labels = np.unique(y)
    if set(unique_labels).issubset({-1, 1}):
        y = ((y + 1) / 2).astype("float32")
    else:
        y = LabelEncoder().fit_transform(y).astype("float32")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = Sequential()

    model.add(Dense(32, activation='relu',
                    input_shape=(X.shape[1],)))

    model.add(Dense(16, activation='relu'))

    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train,
        y_train,
        epochs=10,
        verbose=0
    )

    loss, acc = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    return f"ANN Accuracy: {acc:.2f}"