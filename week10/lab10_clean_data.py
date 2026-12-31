"""
Week 10 - Data Pre-processing

Cleans student_performance.csv (synthetic data from Week 9) and saves
student_performance_clean.csv:
  1. Missing numeric values are filled with the column median and
     missing text values with the most common value (mode).
  2. Outliers are reported per numeric column using the IQR rule,
     then capped (clipped) to the IQR bounds instead of deleting rows.
  3. Text columns are one-hot encoded with get_dummies(drop_first=True).
  4. Numeric feature columns are scaled with sklearn's StandardScaler.
The target column (final_marks) and the ID column are not scaled;
student_id is dropped because it carries no information.

Run:
    python lab10_clean_data.py
"""

import os
import sys

import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(HERE, "student_performance.csv")
OUTPUT_FILE = os.path.join(HERE, "student_performance_clean.csv")
TARGET = "final_marks"


def fill_missing(data):
    """Median-fill numeric columns, mode-fill text columns."""
    for column in data.columns:
        missing = int(data[column].isna().sum())
        if missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(data[column]):
            fill_value = data[column].median()
            data[column] = data[column].fillna(fill_value)
            print("Filled %d missing in %-18s with median %.2f"
                  % (missing, column, fill_value))
        else:
            fill_value = data[column].mode()[0]
            data[column] = data[column].fillna(fill_value)
            print("Filled %d missing in %-18s with mode %r"
                  % (missing, column, fill_value))
    return data


def report_and_cap_outliers(data, numeric_columns):
    """Print IQR outlier counts, then clip values to the bounds."""
    print("\nIQR outlier report (values outside Q1-1.5*IQR .. Q3+1.5*IQR):")
    for column in numeric_columns:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((data[column] < lower) |
                     (data[column] > upper)).sum())
        print("  %-18s bounds [%7.2f, %7.2f]  outliers: %d"
              % (column, lower, upper, count))
        data[column] = data[column].clip(lower, upper)
    return data


def main():
    if not os.path.exists(INPUT_FILE):
        print("student_performance.csv not found in this folder.")
        sys.exit(1)
    data = pd.read_csv(INPUT_FILE)
    print("Loaded shape:", data.shape)
    print("Missing values before cleaning:")
    print(data.isna().sum().to_string())

    data = data.drop(columns=["student_id"])
    data = fill_missing(data)

    numeric_columns = [c for c in data.select_dtypes(include="number")
                       .columns if c != TARGET]
    data = report_and_cap_outliers(data, numeric_columns)

    text_columns = list(data.select_dtypes(include=["object", "string"])
                        .columns)
    print("\nOne-hot encoding text columns (drop_first=True):",
          text_columns)
    data = pd.get_dummies(data, columns=text_columns, drop_first=True,
                          dtype=int)

    print("Scaling numeric features with StandardScaler:",
          numeric_columns)
    scaler = StandardScaler()
    data[numeric_columns] = scaler.fit_transform(data[numeric_columns])

    print("\nMissing values after cleaning:",
          int(data.isna().sum().sum()))
    print("Clean shape:", data.shape)
    print("Clean columns:", list(data.columns))
    print(data.head().round(3).to_string(index=False))
    data.to_csv(OUTPUT_FILE, index=False)
    print("\nSaved cleaned data to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
