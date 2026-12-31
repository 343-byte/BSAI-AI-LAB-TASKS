"""
Week 13 (Part 2) - Explore and Model the Titanic-Pattern Data

Explores the synthetic passenger data, engineers two extra features
(family_size = sibsp + parch + 1, and is_alone), then compares three
classifiers: Decision Tree, Gradient Boosting and Logistic
Regression. Each uses the same preprocessing pipeline (median/mode
imputation, StandardScaler, one-hot encoding). The most accurate
model on the test set is saved as titanic_model.pkl for the Flask app.

Run:
    python lab13_create_passengers.py   (first, if the CSV does not exist yet)
    python lab13_survival_models.py
"""

import os
import pickle
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "titanic_passengers.csv")
MODEL_FILE = os.path.join(HERE, "titanic_model.pkl")

NUMERIC_FEATURES = ["pclass", "age", "fare", "family_size", "is_alone"]
TEXT_FEATURES = ["sex", "embarked"]
TARGET = "survived"


def add_features(data):
    data = data.copy()
    data["family_size"] = data["sibsp"] + data["parch"] + 1
    data["is_alone"] = (data["family_size"] == 1).astype(int)
    return data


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


def explore(data):
    print("Shape:", data.shape)
    print("\nMissing values:")
    print(data.isna().sum().to_string())
    print("\nOverall survival rate: %.1f%%"
          % (100 * data[TARGET].mean()))
    print("\nSurvival rate by sex:")
    print((data.groupby("sex")[TARGET].mean() * 100)
          .round(1).to_string())
    print("\nSurvival rate by passenger class:")
    print((data.groupby("pclass")[TARGET].mean() * 100)
          .round(1).to_string())
    print("\nPassengers per embarkation port (value_counts):")
    print(data["embarked"].value_counts().to_string())
    print("\nAverage age of survivors vs non-survivors:")
    print(data.groupby(TARGET)["age"].mean().round(1).to_string())


def main():
    if not os.path.exists(CSV_FILE):
        print("titanic_passengers.csv not found. "
              "Run lab13_create_passengers.py first.")
        sys.exit(1)
    data = add_features(pd.read_csv(CSV_FILE))
    explore(data)

    features = data[NUMERIC_FEATURES + TEXT_FEATURES]
    target = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=9,
        stratify=target)
    print("\nTrain:", len(x_train), "| Test:", len(x_test),
          "(80/20 split, seed 9, stratified)")

    candidates = {
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=5, random_state=9),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            random_state=9),
        "LogisticRegression": LogisticRegression(max_iter=1000),
    }
    results = {}
    for name, model in candidates.items():
        pipeline = build_pipeline(model)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = (accuracy, pipeline)
        print("\n%s accuracy = %.3f" % (name, accuracy))
        print(classification_report(
            y_test, predictions,
            target_names=["did not survive", "survived"], digits=3))

    best_name = max(results, key=lambda name: results[name][0])
    print("Best model by accuracy:", best_name,
          "(%.3f)" % results[best_name][0])
    with open(MODEL_FILE, "wb") as handle:
        pickle.dump(results[best_name][1], handle)
    print("Saved best model to", MODEL_FILE)


if __name__ == "__main__":
    main()
