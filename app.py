
import os
import json
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


# ---------------- LOAD ARTIFACTS ----------------

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/ann_model.keras")
    scaler = joblib.load("models/ann_scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()


# Load latest ANN evaluation metrics
with open("models/ann_metrics.json", "r") as file:
    ann_metrics = json.load(file)


# Linear Regression baseline from the same test split
metrics = pd.DataFrame({
    "Model": ["Linear Regression", "ANN"],
    "MAE": [0.5332, ann_metrics["MAE"]],
    "RMSE": [0.7456, ann_metrics["RMSE"]],
    "R²": [0.5758, ann_metrics["R2"]]
})


# ---------------- HEADER ----------------

st.title("🏠 AI House Price Prediction")

st.write(
    "An end-to-end machine learning application "
    "using an Artificial Neural Network."
)

prediction_tab, performance_tab = st.tabs([
    "🏡 House Price Prediction",
    "📊 Model Performance"
])


# ---------------- PREDICTION TAB ----------------

with prediction_tab:

    st.subheader("Enter Property Details")

    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input(
            "Median Income (in $10,000s)",
            min_value=0.5,
            max_value=15.0,
            value=3.87
        )

        house_age = st.number_input(
            "House Age",
            min_value=1.0,
            max_value=52.0,
            value=28.0
        )

        ave_rooms = st.number_input(
            "Average Rooms",
            min_value=0.8,
            max_value=15.0,
            value=5.4
        )

        ave_bedrms = st.number_input(
            "Average Bedrooms",
            min_value=0.3,
            max_value=5.0,
            value=1.1
        )

    with col2:
        population = st.number_input(
            "Population",
            min_value=1.0,
            max_value=40000.0,
            value=1000.0
        )

        ave_occup = st.number_input(
            "Average Occupancy",
            min_value=0.5,
            max_value=10.0,
            value=3.0
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.5,
            max_value=42.0,
            value=35.6
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-124.4,
            max_value=-114.3,
            value=-119.6
        )

    if st.button("Predict House Price", type="primary"):

        feature_names = [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]

        features = pd.DataFrame([[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]], columns=feature_names)

        scaled_features = scaler.transform(features)

        prediction = model.predict(
            scaled_features,
            verbose=0
        )[0][0]

        price = prediction * 100000

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated House Value",
            f"${price:,.2f}"
        )

        st.caption(
            "Experimental estimate based on the California "
            "Housing dataset. Not a real estate appraisal."
        )


# ---------------- PERFORMANCE TAB ----------------

with performance_tab:

    st.subheader("Model Evaluation")

    st.write(
        "Comparison of Linear Regression and ANN "
        "on the same test dataset."
    )

    # Calculate improvement over baseline
    mae_improvement = (
        (0.5332 - ann_metrics["MAE"]) / 0.5332
    ) * 100

    rmse_improvement = (
        (0.7456 - ann_metrics["RMSE"]) / 0.7456
    ) * 100

    r2_improvement = ann_metrics["R2"] - 0.5758

    # Performance summary
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "ANN MAE",
        f"{ann_metrics['MAE']:.4f}",
        delta=f"{mae_improvement:.2f}% vs baseline"
    )

    c2.metric(
        "ANN RMSE",
        f"{ann_metrics['RMSE']:.4f}",
        delta=f"{rmse_improvement:.2f}% vs baseline"
    )

    c3.metric(
        "ANN R² Score",
        f"{ann_metrics['R2']:.4f}",
        delta=f"+{r2_improvement:.4f}"
    )

    st.divider()

    # Metrics comparison
    st.subheader("Complete Metrics Comparison")

    display_metrics = metrics.set_index("Model")

    st.dataframe(
        display_metrics.style.format("{:.4f}"),
        use_container_width=True
    )

    # MAE chart
    st.divider()
    st.subheader("MAE Comparison")

    st.bar_chart(
        metrics.set_index("Model")[["MAE"]]
    )

    st.caption(
        "Lower MAE indicates better prediction accuracy."
    )

    # RMSE chart
    st.subheader("RMSE Comparison")

    st.bar_chart(
        metrics.set_index("Model")[["RMSE"]]
    )

    st.caption(
        "Lower RMSE indicates smaller prediction errors."
    )

    # R2 chart
    st.subheader("R² Score Comparison")

    st.bar_chart(
        metrics.set_index("Model")[["R²"]]
    )

    st.caption(
        "Higher R² indicates that the model explains "
        "more variation in the target values."
    )

    # Actual vs Predicted
    st.divider()
    st.subheader("Actual vs Predicted Values")

    prediction_file = "data/ann_predictions.csv"

    if os.path.exists(prediction_file):

        predictions_df = pd.read_csv(prediction_file)

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.scatter(
            predictions_df["Actual"],
            predictions_df["Predicted"],
            alpha=0.35
        )

        # Ideal prediction reference line
        min_value = min(
            predictions_df["Actual"].min(),
            predictions_df["Predicted"].min()
        )

        max_value = max(
            predictions_df["Actual"].max(),
            predictions_df["Predicted"].max()
        )

        ax.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--",
            label="Ideal Prediction"
        )

        ax.set_xlabel("Actual House Value ($100,000s)")
        ax.set_ylabel("Predicted House Value ($100,000s)")
        ax.set_title("Actual vs Predicted House Prices")
        ax.legend()
        ax.grid(alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Points closer to the diagonal line represent "
            "more accurate predictions."
        )

    else:
        st.warning(
            "Prediction data not found. Run src/train_ann.py first."
        )

    # Training history
    st.divider()
    st.subheader("Training and Validation Loss")

    history_file = "data/training_history.csv"

    if os.path.exists(history_file):

        history_df = pd.read_csv(history_file)

        loss_df = history_df[
            ["loss", "val_loss"]
        ].rename(columns={
            "loss": "Training Loss",
            "val_loss": "Validation Loss"
        })

        st.line_chart(loss_df)

        st.caption(
            "Training loss measures error on training data. "
            "Validation loss measures error on held-out "
            "validation data during training."
        )

    else:
        st.warning(
            "Training history not found. Run src/train_ann.py first."
        )

    st.success(
        "The ANN performed better than Linear Regression "
        "on this evaluation test split."
    )

    st.info(
        "Metrics are loaded from the saved evaluation results. "
        "They are not recalculated during each app session."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Built with Python, TensorFlow, Scikit-learn and Streamlit | "
    "California Housing Price Prediction"
)
