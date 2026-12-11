
import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Reproducibility
np.random.seed(42)
tf.keras.utils.set_random_seed(42)

# 2. Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# 3. Load dataset
df = fetch_california_housing(as_frame=True).frame

# 4. Separate features and target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 6. Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Build ANN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear")
])

# 8. Compile model
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# 9. Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)

# 10. Train model
history = model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# 11. Predict on test data
y_pred = model.predict(
    X_test_scaled,
    verbose=0
).flatten()

# 12. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

metrics = {
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2)
}

print("\n===== ANN RESULTS =====")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print(f"\nEpochs completed: {len(history.history['loss'])}")

# 13. Save model and scaler
model.save("models/ann_model.keras")
joblib.dump(scaler, "models/ann_scaler.pkl")

# 14. Save actual vs predicted values
predictions_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

predictions_df.to_csv(
    "data/ann_predictions.csv",
    index=False
)

# 15. Save training history
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "data/training_history.csv",
    index=False
)

# 16. Save evaluation metrics
with open("models/ann_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nAll artifacts saved successfully!")
print("- models/ann_model.keras")
print("- models/ann_scaler.pkl")
print("- models/ann_metrics.json")
print("- data/ann_predictions.csv")
print("- data/training_history.csv")
