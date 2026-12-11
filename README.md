# 🏠 AI House Price Prediction

An end-to-end Machine Learning application that predicts California house prices using an Artificial Neural Network (ANN). Built with Python, TensorFlow, Scikit-learn and Streamlit.

## Overview

This project uses the California Housing dataset to estimate median house values based on eight property and neighborhood features.

It includes data preprocessing, exploratory data analysis, a Linear Regression baseline, ANN model training, model evaluation and an interactive Streamlit application.

## Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature scaling
- Linear Regression baseline model
- Artificial Neural Network using TensorFlow/Keras
- Early stopping to reduce unnecessary training
- MAE, MSE, RMSE and R² evaluation
- Actual vs Predicted visualization
- Training vs Validation Loss visualization
- Interactive house price prediction dashboard

## Technology Stack

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy and Pandas
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Dataset

California Housing dataset from Scikit-learn.

- 20,640 records
- 8 input features
- 1 target variable: `MedHouseVal`

The target is expressed in units of $100,000.

## Model Architecture

The ANN uses the following architecture:

- Input layer: 8 features
- Hidden layer 1: 64 neurons, ReLU
- Hidden layer 2: 32 neurons, ReLU
- Output layer: 1 neuron, Linear activation

Training configuration:

- Optimizer: Adam
- Loss function: Mean Squared Error
- Metric: Mean Absolute Error
- Batch size: 32
- Maximum epochs: 100
- Early stopping patience: 8
- Train/test split: 80/20

## Model Performance

| Metric | Linear Regression | ANN |
|---|---:|---:|
| MAE | 0.5332 | 0.3648 |
| RMSE | 0.7456 | 0.5477 |
| R² | 0.5758 | 0.7710 |

The ANN achieved approximately 31.59% lower MAE and 26.54% lower RMSE than the Linear Regression baseline on the evaluation test split.

## Project Structure

```text
house-price-prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── ann_predictions.csv
│   └── training_history.csv
├── models/
│   ├── ann_model.keras
│   ├── ann_scaler.pkl
│   └── ann_metrics.json
├── notebooks/
│   └── eda.py
└── src/
    ├── preprocessing.py
    ├── train.py
    └── train_ann.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/tariqaziz123/house-price-prediction.git
cd house-price-prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows Git Bash:

```bash
source venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, usually:

`http://localhost:8501`

## Train the Model Again

```bash
python src/train_ann.py
```

This generates the trained model, scaler, evaluation metrics, predictions and training history.

## Limitations

- The model is trained on California Housing data and should not be used to estimate property values in other regions.
- The dataset's target values are capped around $500,000, which limits predictions for higher-value properties.
- Predictions are experimental estimates, not professional real estate appraisals.

## Future Improvements

- Hyperparameter tuning
- Cross-validation
- Additional model comparisons
- Model deployment to Streamlit Community Cloud
- Improved prediction uncertainty analysis

## Author

Tariq Aziz

GitHub: https://github.com/tariqaziz123

LinkedIn: https://www.linkedin.com/in/tariq-aziz-dev