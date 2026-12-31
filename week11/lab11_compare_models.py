"""
Week 11 - Train and Compare Two Regression Models

Predicts final_marks from the synthetic student dataset. The data is
split 75% train / 25% test. Two different regressors are compared:
K-Nearest Neighbours (KNeighborsRegressor) and Gradient Boosting
(GradientBoostingRegressor). Both sit inside the same preprocessing
pipeline (median imputation + StandardScaler for numbers, one-hot
encoding for text), so the saved model accepts raw input rows.
The better model by R2 is saved as marks_model.pkl for Week 12.

Run:
    python lab11_compare_models.py
"""

import os
import pickle
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "student_performance.csv")
MODEL_FILE = os.path.join(HERE, "marks_model.pkl")

NUMERIC_FEATURES = ["study_hours", "attendance_percent",
                    "previous_marks", "sleep_hours"]
TEXT_FEATURES = ["gender", "department"]
TARGET = "final_marks"


def build_pipeline(model):
    preprocessing = ColumnTransformer([
        ("numbers", Pipeline([
            ("fill_missing", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("text", Pipeline([
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]), TEXT_FEATURES),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


def evaluate(name, pipeline, x_test, y_test):
    predictions = pipeline.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    print("%-28s MAE = %.3f   RMSE = %.3f   R2 = %.3f"
          % (name, mae, rmse, r2))
    return r2


def main():
    if not os.path.exists(CSV_FILE):
        print("student_performance.csv not found in this folder.")
        sys.exit(1)
    data = pd.read_csv(CSV_FILE)
    features = data[NUMERIC_FEATURES + TEXT_FEATURES]
    target = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=17)
    print("Rows:", len(data), "| Train:", len(x_train),
          "| Test:", len(x_test), "(75/25 split, seed 17)")

    candidates = {
        "KNeighborsRegressor (k=7)": KNeighborsRegressor(n_neighbors=7),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.06, max_depth=3,
            random_state=17),
    }
    results = {}
    for name, model in candidates.items():
        pipeline = build_pipeline(model)
        pipeline.fit(x_train, y_train)
        results[name] = (evaluate(name, pipeline, x_test, y_test),
                         pipeline)

    best_name = max(results, key=lambda name: results[name][0])
    print("\nBest model by R2:", best_name)
    with open(MODEL_FILE, "wb") as handle:
        pickle.dump(results[best_name][1], handle)
    print("Saved best model to", MODEL_FILE)

    sample = pd.DataFrame([{
        "study_hours": 6.0, "attendance_percent": 90.0,
        "previous_marks": 75.0, "sleep_hours": 7.5,
        "gender": "Female", "department": "Artificial Intelligence",
    }])
    prediction = results[best_name][1].predict(sample)[0]
    print("Sample prediction for a regular student: %.1f marks"
          % prediction)


if __name__ == "__main__":
    main()
