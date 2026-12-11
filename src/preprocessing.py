
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


def load_data():
    dataset = fetch_california_housing(as_frame=True)
    return dataset.frame


def prepare_data(df):
    # Separate features and target
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Scale features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler for future predictions
    joblib.dump(scaler, "models/scaler.pkl")

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])

    print("Training scaled shape:", X_train_scaled.shape)
    print("Testing scaled shape:", X_test_scaled.shape)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


if __name__ == "__main__":
    df = load_data()
    prepare_data(df)
